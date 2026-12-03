import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

# ==============================================================================
# COSTANTI ANATOMICHE E INDICI GIUNTI
# ==============================================================================
# Nota su SMPL: `body_pose` ha 23 giunti (indici 0..22), sfalsati di -1 rispetto
# ai 24 giunti nativi (`native_joints`, dove l'indice 0 e' Pelvis/global_orient).
BP_L_HIP, BP_R_HIP = 0, 1
BP_HIPS = [BP_L_HIP, BP_R_HIP]
BP_SPINE1, BP_SPINE2, BP_SPINE3 = 2, 5, 8
BP_SPINE = [BP_SPINE1, BP_SPINE2, BP_SPINE3]
BP_KNEES = [3, 4]             # L_Knee, R_Knee
BP_ANKLES = [6, 7]            # L_Ankle, R_Ankle
BP_FEET = [9, 10]             # L_Foot, R_Foot
BP_NECK, BP_HEAD = 11, 14
BP_NECK_HEAD = [BP_NECK, BP_HEAD]
BP_COLLARS = [12, 13]         # L_Collar, R_Collar
BP_SHOULDERS = [15, 16]       # L_Shoulder, R_Shoulder
BP_L_ELBOW, BP_R_ELBOW = 17, 18
BP_ELBOWS = [BP_L_ELBOW, BP_R_ELBOW]
BP_WRISTS = [19, 20]          # L_Wrist, R_Wrist
BP_HANDS = [21, 22]           # L_Hand, R_Hand

# Gruppi funzionali usati dai prior biomeccanici e dal modulo anti-collisione
BP_FREE_LIMBS = [0, 1, 3, 4, 15, 16, 17, 18]         # Anche, ginocchia, spalle, gomiti
BP_EXTREMITIES = [9, 10, 21, 22]                     # Piedi e mani
BP_DISTAL_TEMPORAL = [6, 7, 9, 10, 19, 20, 21, 22]   # Caviglie, piedi, polsi, mani
BP_ARMS_ALL = [15, 16, 17, 18, 19, 20, 21, 22]       # Spalle, gomiti, polsi, mani
BP_TORSO_HEAD = [2, 5, 8, 11, 14]                    # Colonna, collo, testa
BP_LOWER_BODY = [0, 1, 3, 4, 6, 7, 9, 10]            # Anche, ginocchia, caviglie, piedi

# Coppie di segmenti sui 18 giunti canonici per la loss direzionale.
# La coppia (10, 11) Neck->Head e' esclusa: con un singolo keypoint cranico senza
# landmark facciali la direzione dello sguardo non e' osservabile e introduce leva sul collo.
LIMB_DIR_PAIRS = [
    (0, 9), (9, 10),                                 # Tronco: Hips->Spine->Neck
    (12, 13), (15, 16), (13, 14), (16, 17),          # Braccia: Spalla->Gomito->Mano
    (1, 2), (5, 6), (2, 3), (6, 7), (3, 4), (7, 8),  # Gambe: Anca->Ginocchio->Caviglia->Piede
]
FOOT_DIR_PAIRS = {(3, 4), (7, 8)}

# Giunti rigidi del tronco usati nello sweep iniziale multi-yaw in T-pose (esclude ginocchia flesse)
TORSO_RIGID_IDX = [0, 1, 5, 9, 10, 12, 15]

# Sottoinsieme rigido esteso usato nello stadio rigido e nel confronto tra frame consecutivi
RIGID_SUB_IDX = [0, 1, 2, 5, 6, 9, 10, 12, 15]

# ==============================================================================
# TABELLA CENTRALIZZATA DEI PESI DELLA FUNZIONE DI COSTO
# ==============================================================================
# Default tarati sulla Fase 1 (4 camere Full HD @ 12 FPS, temporal_loss_mode='huber').
# La Fase 2 (5-6 camere 4K @ 5 FPS) sovrascrive solo reproj_2d, reproj_2d_gm_sigma,
# temp_vel_pose, temp_vel_transl e temporal_loss_mode='l2' tramite __init__.
LOSS_WEIGHTS = {
    'rigid_3d':            80.0,   # Allineamento rigido robusto per-frame (transl + global_orient)
    'joint_3d_gm':         60.0,   # Termine 3D robusto (Geman-McClure)
    'joint_3d_gm_sigma':    0.16,  # Scala robusto 3D (metri)
    'joint_3d_mse':        85.0,   # Fine-tuning 3D (SmoothL1/Huber: MSE su errori normali, lineare su outlier)
    'limb_dir':             4.5,   # Coerenza direzionale dei segmenti ossei
    'limb_dir_foot_scale':  0.7,   # Peso ridotto sui segmenti caviglia->piede
    'ground_pen':         180.0,   # Penalizzazione penetrazione vertici suola sotto ground_plane_z
    'ground_margin_m':      0.0,   # Tolleranza verticale sul piano d'appoggio (metri)
    'torso_shape_prior':    1.0,   # Regolarizzazione geometrica adimensionale del tronco in T-pose (0.0 = off)
    'reproj_2d':            0.025, # Riproiezione 2D multi-vista (Fase 2: 0.012)
    'reproj_2d_gm_sigma':  20.0,   # Scala robusto 2D in pixel (Fase 2: 18.0)
    'reproj_2d_occluded_w': 0.25,  # Peso ridotto sui keypoint parzialmente occlusi (v=1)
    'orient_anchor_rigid':  0.8,   # Ancoraggio orientamento globale su SO(3) (fase rigida)
    'orient_anchor_full':   0.06,  # Ancoraggio orientamento globale su SO(3) (fase completa)
    'pose_prior':           0.012, # Regolarizzazione L2 pesata di body_pose
    'ankle_prior':          2.0,   # Penalizzazione torsioni innaturali delle caviglie
    'anatomical_limits':    4.0,   # Limiti articolari fisiologici (anche, ginocchia, gomiti, colonna, collo/testa)
    'temp_vel_pose':        0.45,  # Continuità temporale su body_pose (Fase 2: 0.06)
    'temp_vel_transl':      0.15,  # Continuità temporale su transl (Fase 2: 0.01)
}


# ==============================================================================
# FUNZIONI DI COSTO E GEOMETRIA ROTAZIONALE SU SO(3)
# ==============================================================================

def geman_mcclure_loss(residual, sigma):
    """M-stimatore robusto di Geman-McClure: quadratico vicino a zero, satura sugli outlier."""
    sq_res = residual ** 2
    sq_sigma = sigma ** 2
    return torch.mean(sq_res / (sq_res + sq_sigma)) * sq_sigma


def compute_anatomical_limits_loss(bp):
    """
    Limiti articolari fisiologici sui 23 giunti di `body_pose` (condivisi con `collision_resolver.py`):
    - Anche (BP_HIPS): lascia liberi scatti e salti, penalizza solo oltre ~40° twist/estensione.
    - Ginocchia (BP_KNEES): impedisce iperestensione in avanti e flessione laterale/torsione.
    - Gomiti (BP_ELBOWS): impedisce iperestensione oltre il piano anatomico.
    - Colonna (BP_SPINE): limita lordosi accentuata e curve a S tra Spine1, Spine2 e Spine3.
    - Collo e Testa (BP_NECK_HEAD): impedisce estensione eccessiva all'indietro e rollio laterale.
    """
    hip_pen = (
        torch.mean(F.relu(torch.abs(bp[:, BP_HIPS, 1]) - 0.70) ** 2) * 1.5
        + torch.mean(F.relu(bp[:, BP_HIPS, 0] - 0.65) ** 2) * 1.5
        + torch.mean(F.relu(-bp[:, BP_L_HIP, 2] - 0.45) ** 2 + F.relu(bp[:, BP_R_HIP, 2] - 0.45) ** 2) * 1.5
    )
    knee_pen = F.relu(-bp[:, BP_KNEES, 0] - 0.05) ** 2 + 0.6 * (bp[:, BP_KNEES, 1:3] ** 2).sum(dim=-1)
    elbow_pen = F.relu(bp[:, BP_L_ELBOW, 1] - 0.08) ** 2 + F.relu(-bp[:, BP_R_ELBOW, 1] - 0.08) ** 2
    spine_ext_pen = (
        (bp[:, BP_SPINE1, 0] ** 2) * 2.5
        + torch.mean(F.relu(-bp[:, BP_SPINE, 0] - 0.06) ** 2) * 4.0
        + torch.mean((bp[:, BP_SPINE2, :] - bp[:, BP_SPINE1, :]) ** 2 + (bp[:, BP_SPINE3, :] - bp[:, BP_SPINE2, :]) ** 2) * 0.6
    )
    neck_head_pen = (
        torch.mean(F.relu(-bp[:, BP_NECK_HEAD, 0] - 0.08) ** 2) * 3.5
        + torch.mean(F.relu(-(bp[:, BP_NECK, 0] + bp[:, BP_HEAD, 0]) - 0.12) ** 2) * 3.5
        + torch.mean(bp[:, BP_NECK_HEAD, 2] ** 2) * 0.8
    )
    return (
        hip_pen
        + torch.mean(knee_pen)
        + torch.mean(elbow_pen)
        + torch.mean(spine_ext_pen)
        + neck_head_pen
    )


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


def _rotmat_to_axis_angle_vec_np(R):
    """Converte matrici SO(3) (..., 3, 3) in vettori di Rodrigues (..., 3) in modo vettorizzato."""
    orig_shape = R.shape[:-2]
    Rf = R.reshape(-1, 3, 3).astype(np.float64)
    tr = Rf[:, 0, 0] + Rf[:, 1, 1] + Rf[:, 2, 2]
    cos_t = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
    theta = np.arccos(cos_t)
    w = np.stack([
        Rf[:, 2, 1] - Rf[:, 1, 2],
        Rf[:, 0, 2] - Rf[:, 2, 0],
        Rf[:, 1, 0] - Rf[:, 0, 1],
    ], axis=-1)

    out = np.zeros((len(Rf), 3), dtype=np.float64)
    small = theta < 1e-5
    large = theta > (np.pi - 1e-3)
    mid = (~small) & (~large)

    out[small] = 0.5 * w[small]
    if np.any(mid):
        scale = theta[mid] / (2.0 * np.sin(theta[mid]))
        out[mid] = scale[:, None] * w[mid]
    if np.any(large):
        for idx in np.where(large)[0]:
            rv, _ = cv2.Rodrigues(Rf[idx])
            out[idx] = rv.reshape(3)
    return out.reshape(*orig_shape, 3)


# ==============================================================================
# POST-PROCESSING TEMPORALE ADATTIVO ZERO-PHASE SU SO(3)
# ==============================================================================

def _smooth_rotations_so3(aa_seq, speed_scale_rad=0.14):
    """
    Smoothing temporale zero-phase adattivo nello spazio tangente di SO(3):
    - opera sulle rotazioni relative R_t^T @ R_{t+k} (immune ai salti +/- pi di Rodrigues);
    - su giunti statici o con tremolio alternato applica il kernel gaussiano/binomiale
      a 5 frame [1, 4, 6, 4, 1] / 16 (abbatte il jitter ad alta frequenza);
    - durante movimenti rapidi (scatti, salti, palleggi, terzo tempo) passa progressivamente
      al kernel Savitzky-Golay cubico [-3, 12, 17, 12, -3] / 35 preservando picchi e accelerazioni.
    """
    n_frames = aa_seq.shape[0]
    k_gauss = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0
    k_sg = np.array([-3.0, 12.0, 17.0, 12.0, -3.0], dtype=np.float64) / 35.0

    R = _axis_angle_to_rotmat_np(aa_seq)
    padded = np.pad(R, ((2, 2),) + ((0, 0),) * (R.ndim - 1), mode='edge')

    R_t_T = np.swapaxes(R, -1, -2)
    omegas = [
        _rotmat_to_axis_angle_vec_np(np.matmul(R_t_T, padded[offset:offset + n_frames]))
        for offset in range(5)
    ]
    omegas = np.stack(omegas, axis=-2)  # [T, ..., 5, 3]

    # Differenze a lag pari: nulle sul jitter alternato (+1, -1, +1), sensibili a velocità e picchi
    d_c = 0.5 * np.linalg.norm(omegas[..., 3, :] - omegas[..., 1, :], axis=-1)
    d_p = 0.5 * np.linalg.norm(omegas[..., 4, :], axis=-1)
    d_m = 0.5 * np.linalg.norm(omegas[..., 0, :], axis=-1)
    motion = np.maximum(d_c, np.maximum(d_p, d_m))

    alpha = ((motion ** 2) / (motion ** 2 + (speed_scale_rad ** 2) + 1e-12))[..., None]
    w_g = np.tensordot(omegas, k_gauss, axes=([-2], [0]))
    w_s = np.tensordot(omegas, k_sg, axes=([-2], [0]))
    w_bar = (1.0 - alpha) * w_g + alpha * w_s

    R_smooth = np.matmul(R, _axis_angle_to_rotmat_np(w_bar))
    return _rotmat_to_axis_angle_np(R_smooth)


def _smooth_linear_adaptive(arr, speed_scale_m=0.04):
    """
    Smoothing temporale zero-phase adattivo per-asse (gaussiano <-> Savitzky-Golay a 5 frame):
    elimina il tremolio in fase statica e preserva picchi di salto e scatti.
    """
    n_frames = arr.shape[0]
    k_gauss = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0
    k_sg = np.array([-3.0, 12.0, 17.0, 12.0, -3.0], dtype=np.float64) / 35.0

    arr_f = arr.astype(np.float64)
    padded = np.pad(arr_f, ((2, 2),) + ((0, 0),) * (arr_f.ndim - 1), mode='edge')

    d_c = 0.5 * np.abs(padded[3:3 + n_frames] - padded[1:1 + n_frames])
    d_p = 0.5 * np.abs(padded[4:4 + n_frames] - padded[2:2 + n_frames])
    d_m = 0.5 * np.abs(padded[2:2 + n_frames] - padded[0:n_frames])
    motion = np.maximum(d_c, np.maximum(d_p, d_m))

    alpha = (motion ** 2) / (motion ** 2 + (speed_scale_m ** 2) + 1e-12)

    out_g = np.zeros_like(arr_f)
    out_s = np.zeros_like(arr_f)
    for i in range(5):
        out_g += k_gauss[i] * padded[i:i + n_frames]
        out_s += k_sg[i] * padded[i:i + n_frames]
    return ((1.0 - alpha) * out_g + alpha * out_s).astype(arr.dtype)


def smooth_smpl_sequence(
    seq_params,
    sorted_keys,
    min_frames=5,
    pose_speed_scale=0.14,
    orient_speed_scale=0.10,
    transl_speed_scale=0.04,
):
    """
    Post-processing bidirezionale zero-phase adattivo sui parametri SMPL di una sequenza:
    usa smoothing geodetico adattivo su SO(3) per global_orient e body_pose (immune ai
    salti di segno a 180 gradi) e filtro adattivo per-asse per la traslazione.
    Si attiva solo se la sequenza ha almeno `min_frames` frame validi.
    """
    valid_keys = [k for k in sorted_keys if k in seq_params]
    n_frames = len(valid_keys)
    if n_frames < min_frames:
        return seq_params

    poses = np.stack([seq_params[k]['body_pose'] for k in valid_keys], axis=0)      # [T, 1, 23, 3]
    orients = np.stack([seq_params[k]['global_orient'] for k in valid_keys], axis=0) # [T, 1, 1, 3]
    transls = np.stack([seq_params[k]['transl'] for k in valid_keys], axis=0)        # [T, 1, 3]

    poses_s = _smooth_rotations_so3(poses, speed_scale_rad=pose_speed_scale)
    orients_s = _smooth_rotations_so3(orients, speed_scale_rad=orient_speed_scale)
    transls_s = _smooth_linear_adaptive(transls, speed_scale_m=transl_speed_scale)

    for idx, k in enumerate(valid_keys):
        seq_params[k]['body_pose'] = poses_s[idx]
        seq_params[k]['global_orient'] = orients_s[idx]
        seq_params[k]['transl'] = transls_s[idx]

    return seq_params


# ==============================================================================
# OTTIMIZZATORE SMPL UNIFICATO (FASE 1 SINGLE-PLAYER & FASE 2 MULTI-PLAYER)
# ==============================================================================

class SMPLOptimizer:
    """
    Ottimizzatore SMPL unificato per Fase 1 (Single-Player) e Fase 2 (Multi-Player):
    1. Estrazione di 18 giunti virtuali Sanbapolis (fusione SMPL Nativo + COCO-17,
       curvatura vertebrale reale e giunto cranico centrato sulle orecchie).
    2. Calibrazione della forma (`betas[0:10]`) e di 6 parametri topologici, con prior
       geometrico adimensionale sui vertici del tronco in T-pose (agnostico al genere).
    3. Fitting in 2 stadi per-frame: inizializzazione multi-yaw robusta (Geman-McClure +
       mediana) -> stadio rigido -> ottimizzazione articolare 3D+2D con limiti fisiologici
       e proiezione finale sul piano di appoggio (`Z >= ground_plane_z`).
    """

    def __init__(
        self,
        smpl_wrapper,
        loss_weights=None,
        hip_width_max=2.50,
        beta0_min=-2.5,
        ground_plane_z=0.0,
        temporal_loss_mode='huber',
    ):
        if temporal_loss_mode not in ('huber', 'l2'):
            raise ValueError(f"temporal_loss_mode non valido: '{temporal_loss_mode}' (attesi 'huber' o 'l2').")

        self.device = smpl_wrapper.device
        self.smpl_wrapper = smpl_wrapper
        self.temporal_loss_mode = temporal_loss_mode

        self.loss_weights = dict(LOSS_WEIGHTS)
        if loss_weights:
            self.loss_weights.update(loss_weights)
        self.hip_width_max = float(hip_width_max)
        self.beta0_min = float(beta0_min)
        self.ground_plane_z = None if ground_plane_z is None else float(ground_plane_z)

        self.prev_params = None
        self.calibrated_betas = None

        # 6 parametri topologici calibrati per soggetto (separano gli offset di annotazione dai betas)
        self.spine_alpha = 0.55
        self.hip_width_scale = 1.15
        self.pelvis_base_axial_offset = 0.0
        self.hip_axial_offset = 0.0
        self.hips_sagittal_offset = 0.0
        self.shoulder_width_scale = 1.05

        self._init_joint_weight_tensors()
        self._init_torso_vertex_masks()

    def _init_joint_weight_tensors(self):
        """Inizializza i tensori di pesatura biomeccanica su body_pose (23) e giunti (18)."""
        # Pesi prior biomeccanico sui 23 giunti di body_pose
        pose_w = torch.ones(23, device=self.device)
        pose_w[BP_FREE_LIMBS] = 0.008   # Arti principali molto reattivi
        pose_w[BP_COLLARS] = 0.04       # Clavicole mobili
        pose_w[BP_SPINE] = 3.5          # Colonna lombare/toracica (evita curve a S)
        pose_w[BP_NECK] = 3.5           # Collo stabile
        pose_w[BP_HEAD] = 4.5           # Testa stabile (evita rotazioni innaturali)
        pose_w[BP_ANKLES] = 1.2         # Caviglie
        pose_w[BP_WRISTS] = 2.0         # Polsi
        pose_w[BP_EXTREMITIES] = 5.0    # Estremità (piedi e mani)
        self.pose_prior_weights = pose_w.view(1, 23, 1)

        # Pesi sui 18 giunti canonici nelle loss 3D e 2D
        j_weights = torch.ones(18, device=self.device)
        j_weights[[0, 1, 5]] = 1.8      # Bacino e Anche
        j_weights[[2, 3, 6, 7]] = 1.6   # Ginocchia e Caviglie
        j_weights[[4, 8]] = 1.3         # Piedi
        j_weights[9] = 1.3              # Spine
        j_weights[10] = 1.4             # Neck
        j_weights[11] = 1.0             # Head (peso moderato per non forzare il collo)
        j_weights[[12, 15]] = 1.6       # Spalle
        j_weights[[13, 16]] = 1.5       # Gomiti
        j_weights[[14, 17]] = 1.6       # Mani
        self.joint_loss_weights = j_weights.view(1, 18, 1)

        # Pesi continuità temporale per giunto (usati in modalità 'huber', Fase 1 @ 12 FPS):
        # stabilizzano le estremità dove la torsione assiale e' meno vincolata dai 18 keypoint.
        temp_w = torch.ones(23, device=self.device)
        temp_w[BP_DISTAL_TEMPORAL] = 2.5
        self.temp_pose_weights = temp_w.view(1, 23, 1)

    def _init_torso_vertex_masks(self):
        """Pre-calcola gli indici dei vertici del tronco sulla T-pose neutra (topologia SMPL fissa)."""
        with torch.no_grad():
            out0 = self.smpl_wrapper.forward()
            v = out0['vertices'][0]       # [6890, 3]
            j = out0['native_joints'][0]  # [24+, 3]

            def _select_indices(cond_strict, cond_fallback):
                idx = torch.where(cond_strict)[0]
                if idx.numel() < 6:
                    idx = torch.where(cond_fallback)[0]
                return idx

            mid_front = torch.abs(v[:, 0]) < 0.08
            mid_front_fb = torch.abs(v[:, 0]) < 0.12
            mid_back = torch.abs(v[:, 0]) < 0.09
            mid_back_fb = torch.abs(v[:, 0]) < 0.13

            y_pelvis, y_sp2, y_sp3 = j[0, 1], j[6, 1], j[9, 1]
            z_pelvis, z_sp1, z_sp2 = j[0, 2], j[3, 2], j[6, 2]

            self.idx_chest_front = _select_indices(
                mid_front & (v[:, 1] >= y_sp2) & (v[:, 1] <= y_sp3 + 0.04) & (v[:, 2] > z_sp2),
                mid_front_fb & (v[:, 1] >= y_sp2) & (v[:, 1] <= y_sp3 + 0.05) & (v[:, 2] > z_sp2),
            )
            self.idx_belly_front = _select_indices(
                mid_front & (v[:, 1] >= y_pelvis + 0.02) & (v[:, 1] <= y_sp2) & (v[:, 2] > z_sp1),
                mid_front_fb & (v[:, 1] >= y_pelvis) & (v[:, 1] <= y_sp2) & (v[:, 2] > z_sp1),
            )
            self.idx_lumbar_back = _select_indices(
                mid_back & (v[:, 1] >= y_pelvis + 0.02) & (v[:, 1] <= y_sp2) & (v[:, 2] < z_sp1),
                mid_back_fb & (v[:, 1] >= y_pelvis) & (v[:, 1] <= y_sp2) & (v[:, 2] < z_sp1),
            )
            self.idx_uback_back = _select_indices(
                mid_back & (v[:, 1] >= y_sp2) & (v[:, 1] <= y_sp3 + 0.06) & (v[:, 2] < z_sp2),
                mid_back_fb & (v[:, 1] >= y_sp2) & (v[:, 1] <= y_sp3 + 0.06) & (v[:, 2] < z_sp2),
            )
            self.idx_glute_back = _select_indices(
                mid_back & (v[:, 1] >= y_pelvis - 0.12) & (v[:, 1] <= y_pelvis + 0.02) & (v[:, 2] < z_pelvis),
                mid_back_fb & (v[:, 1] >= y_pelvis - 0.12) & (v[:, 1] <= y_pelvis + 0.02) & (v[:, 2] < z_pelvis),
            )

    def _compute_torso_metrics(self, vertices):
        """
        Misura in modo differenziabile su T-pose (in metri):
        - height: statura totale della mesh in T-pose;
        - belly_vs_chest: sporgenza addome rispetto al petto (<= 0 = addome piatto);
        - waist_depth / chest_depth: profondità antero-posteriore vita e torace;
        - lumbar_arch: curvatura lombare effettiva del profilo esterno posteriore.
        """
        v = vertices[0]

        def _topk_mean(z_vals, k=10, largest=True):
            kk = min(k, int(z_vals.numel()))
            return torch.topk(z_vals, k=kk, largest=largest).values.mean()

        height = (v[:, 1].max() - v[:, 1].min()).clamp(min=1.0)
        chest_f = _topk_mean(v[self.idx_chest_front, 2], k=12, largest=True)
        belly_f = _topk_mean(v[self.idx_belly_front, 2], k=12, largest=True)
        # Profilo esterno della schiena (largest=False = superficie posteriore effettiva)
        lumbar_b = _topk_mean(v[self.idx_lumbar_back, 2], k=10, largest=False)
        uback_b = _topk_mean(v[self.idx_uback_back, 2], k=10, largest=False)
        glute_b = _topk_mean(v[self.idx_glute_back, 2], k=10, largest=False)

        belly_vs_chest = belly_f - chest_f
        waist_depth = belly_f - lumbar_b
        chest_depth = chest_f - uback_b
        lumbar_arch = lumbar_b - torch.minimum(uback_b, glute_b)
        return height, belly_vs_chest, waist_depth, chest_depth, lumbar_arch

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

        # Shift verticale calibrato della linea delle anche e posizionamento relativo di Hips (00)
        hip_line_center = hip_mid_b + self.pelvis_base_axial_offset * torso_dir
        hips_center = (
            hip_line_center
            - self.hip_axial_offset * torso_dir
            + self.hips_sagittal_offset * fwd_dir
        )
        half_hip_vec = 0.50 * (r_hip_b - l_hip_b) * self.hip_width_scale
        r_hip = hip_line_center + half_hip_vec
        l_hip = hip_line_center - half_hip_vec

        # Spine (09) segue la curvatura sagittale/laterale reale della colonna SMPL
        # preservando esattamente la quota assiale calibrata da spine_alpha
        spine_chord_dir = F.normalize(nj[:, 12, :] - nj[:, 0, :], dim=-1, eps=1e-6)
        spine_offset_raw = 0.50 * (nj[:, 3, :] + nj[:, 6, :]) - 0.50 * (nj[:, 0, :] + nj[:, 12, :])
        spine_curve = (
            spine_offset_raw
            - torch.sum(spine_offset_raw * spine_chord_dir, dim=-1, keepdim=True) * spine_chord_dir
        )
        curve_weight = 4.0 * self.spine_alpha * (1.0 - self.spine_alpha)
        spine_joint = (1.0 - self.spine_alpha) * hips_center + self.spine_alpha * neck + curve_weight * spine_curve

        # Head (11): centrata sul cranio (55% testa SMPL + 45% punto medio tra le orecchie COCO cj[:, 3:5]),
        # escludendo gli occhi (cj[:, 1:3]) che spostavano il giunto in avanti creando una leva sul collo.
        head_joint = 0.55 * nj[:, 15, :] + 0.45 * cj[:, 3:5, :].mean(dim=1)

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
            head_joint,                                   # 11: Head
            r_sh,                                         # 12: RShoulder
            0.70 * cj[:, 8, :] + 0.30 * nj[:, 19, :],     # 13: RElbow
            0.45 * nj[:, 21, :] + 0.55 * nj[:, 23, :],    # 14: RHand
            l_sh,                                         # 15: LShoulder
            0.70 * cj[:, 7, :] + 0.30 * nj[:, 18, :],     # 16: LElbow
            0.45 * nj[:, 20, :] + 0.55 * nj[:, 22, :]     # 17: LHand
        ], dim=1)

    # --------------------------------------------------------------------------
    # CALIBRAZIONE FORMA (BETAS) E TOPOLOGIA (6 PARAMETRI)
    # --------------------------------------------------------------------------

    def _calibrate_pelvis_and_spine_geometry(self, seq_np):
        """Passaggio 1: stima spine_alpha, hip_axial_offset e hips_sagittal_offset dai dati 3D."""
        valid_torso = ~np.isnan(seq_np[:, [0, 9, 10], :]).any(axis=(1, 2))
        if valid_torso.sum() >= 1:
            v_hn = seq_np[valid_torso, 10, :] - seq_np[valid_torso, 0, :]
            v_hs = seq_np[valid_torso, 9, :] - seq_np[valid_torso, 0, :]
            self.spine_alpha = float(np.clip(
                np.median(np.sum(v_hs * v_hn, axis=-1) / (np.sum(v_hn ** 2, axis=-1) + 1e-8)),
                0.25, 0.80
            ))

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

    def _update_width_scales(self, seq_np, betas_tensor):
        """Aggiorna i fattori di scala trasversali di bacino e spalle coerenti con `betas_tensor`."""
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

    def _extract_bone_length_targets(self, seq_tensor):
        """Estrae lunghezze ossee mediane e catene composte invarianti alla quota delle anche."""
        hip_free_pairs = [
            (12, 13), (13, 14),  # Braccio destro
            (15, 16), (16, 17),  # Braccio sinistro
            (2, 3), (6, 7),      # Tibie destra e sinistra
        ]
        median_bones = {}
        for i, j in hip_free_pairs:
            vecs = seq_tensor[:, i, :] - seq_tensor[:, j, :]
            valid = ~torch.isnan(vecs).any(dim=-1)
            if valid.sum() >= 1:
                median_bones[(i, j)] = torch.median(torch.norm(vecs[valid], dim=-1)).detach()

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

        return {
            'median_bones': median_bones,
            'obs_rfemur': obs_rfemur,
            'obs_lfemur': obs_lfemur,
            'obs_torso_len': obs_torso_len,
            'target_r_chain': target_r_chain,
            'target_l_chain': target_l_chain,
            'target_mid_chain': target_mid_chain,
        }

    def _calibrate_pelvis_base_shift(self, betas, obs_rfemur, obs_lfemur, obs_torso_len):
        """Passaggio 3: stima lo shift verticale base del blocco bacino (`pelvis_base_axial_offset`)."""
        with torch.no_grad():
            self.pelvis_base_axial_offset = 0.0
            out_final = self.smpl_wrapper.forward(shape_beta=betas)
            smpl_j0 = self.extract_smpl_18_joints(out_final)
            torso_metrics = self._compute_torso_metrics(out_final['vertices'])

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
            return torso_metrics

    def calibrate_shape_from_sequence(self, all_skeletons_3d_np, player_name=""):
        """
        Calibra in 3 passaggi:
        1. Parametri geometrici del tronco/bacino (spine_alpha, hip_axial_offset, hips_sagittal_offset).
        2. Statura e proporzioni (`betas[0:10]`) da lunghezze ossee + prior geometrico adimensionale
           sul tronco in T-pose (invariante a statura e genere del modello SMPL).
        3. Larghezze bacino/spalle e shift verticale base del blocco bacino (`pelvis_base_axial_offset`).
        """
        seq_np = np.array(all_skeletons_3d_np, dtype=np.float32)
        self.pelvis_base_axial_offset = 0.0

        # Pass 1: geometria pura del tronco e del bacino + lunghezze target
        self._calibrate_pelvis_and_spine_geometry(seq_np)
        seq_tensor = torch.tensor(seq_np, dtype=torch.float32, device=self.device)
        targets = self._extract_bone_length_targets(seq_tensor)

        # Inizializzazione neutra (0) senza assunzioni sui segni PCA di uno specifico modello SMPL
        betas = torch.zeros(1, 10, device=self.device)
        self._update_width_scales(seq_np, betas)

        # Pass 2: ottimizzazione betas[0:10] su catene ossee + regolarizzazione tronco adimensionale
        median_bones = targets['median_bones']
        target_r_chain = targets['target_r_chain']
        target_l_chain = targets['target_l_chain']
        target_mid_chain = targets['target_mid_chain']
        torso_w = float(self.loss_weights.get('torso_shape_prior', 1.0))

        has_shape_targets = bool(median_bones) or (
            target_r_chain is not None or target_l_chain is not None or target_mid_chain is not None
        )
        if has_shape_targets:
            reg_weights = torch.tensor(
                [4e-4, 1.5e-3, 1.5e-3, 1.5e-3, 1.5e-3, 1.5e-3, 1.5e-3, 1.5e-3, 2.0e-3, 2.0e-3],
                device=self.device
            )
            with torch.enable_grad():
                beta_opt = betas.clone().detach().requires_grad_(True)
                opt_b = optim.Adam([beta_opt], lr=0.06)
                for _ in range(100):
                    opt_b.zero_grad()

                    out_full = self.smpl_wrapper.forward(shape_beta=beta_opt)
                    smpl_j = self.extract_smpl_18_joints(out_full)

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

                    # Prior geometrico adimensionale sui vertici T-pose: beta[0] e' staccato dal gradiente
                    # per non alterare la statura stimata dalle lunghezze ossee.
                    loss_torso = torch.tensor(0.0, device=self.device)
                    if torso_w > 0.0:
                        beta_for_torso = torch.cat([beta_opt[:, 0:1].detach(), beta_opt[:, 1:]], dim=1)
                        out_torso = self.smpl_wrapper.forward(shape_beta=beta_for_torso)
                        h_t, belly_vs_chest, waist_d, chest_d, lumbar_arch = self._compute_torso_metrics(
                            out_torso['vertices']
                        )
                        belly_pen = F.relu(belly_vs_chest / h_t + 0.003) ** 2
                        waist_pen = F.relu(waist_d / chest_d.clamp(min=0.10) - 0.90) ** 2
                        chest_floor_pen = F.relu(0.112 - chest_d / h_t) ** 2
                        arch_pen = F.relu(lumbar_arch / h_t - 0.004) ** 2
                        loss_torso = torso_w * (
                            50.0 * belly_pen
                            + 1.2 * waist_pen
                            + 50.0 * chest_floor_pen
                            + 180.0 * arch_pen
                        )

                    reg_b = torch.sum(reg_weights * (beta_opt[0] ** 2))
                    (loss_b + loss_torso + reg_b).backward()
                    opt_b.step()

                    with torch.no_grad():
                        beta_opt[:, 0].clamp_(self.beta0_min, 2.5)
                        beta_opt[:, 1:10].clamp_(-2.0, 2.0)

                betas = beta_opt.detach().clone()

        # Pass 3: aggiornamento finale scale larghezza + calibrazione shift pelvico
        self._update_width_scales(seq_np, betas)
        h_f, b_vs_c, w_d, c_d, l_arch = self._calibrate_pelvis_base_shift(
            betas, targets['obs_rfemur'], targets['obs_lfemur'], targets['obs_torso_len']
        )

        self.calibrated_betas = betas.detach().clone()
        tag = f"[{player_name}] " if player_name else ""
        print(f"  [OK] {tag}Calibrazione completata: betas={np.round(betas[0, :6].cpu().numpy(), 2)} | "
              f"T-pose H={h_f.item()*100:.1f}cm, belly-chest={b_vs_c.item()*100:+.1f}cm, "
              f"waistD={w_d.item()*100:.1f}cm, chestD={c_d.item()*100:.1f}cm, arch={l_arch.item()*100:+.1f}cm | "
              f"spine_alpha={self.spine_alpha:.2f}, hip_scale={self.hip_width_scale:.2f}, "
              f"sh_scale={self.shoulder_width_scale:.2f}")

    # --------------------------------------------------------------------------
    # INIZIALIZZAZIONE RIGIDA MULTI-YAW E SELEZIONE CANDIDATO
    # --------------------------------------------------------------------------

    def _init_anatomical_frame(self, target_3d_joints):
        """
        Inizializzazione rigida robusta agli outlier (multi-yaw sweep su 360° con
        punteggio Geman-McClure e traslazione mediana sui soli giunti rigidi del tronco):
        immune a singoli giunti triangolati male e alla flessione delle ginocchia.
        """
        with torch.no_grad():
            betas = self.calibrated_betas if self.calibrated_betas is not None else torch.zeros(1, 10, device=self.device)
            base_out = self.smpl_wrapper.forward(shape_beta=betas)

            q = target_3d_joints[0, :18, :].cpu().numpy().astype(np.float64)
            p = self.extract_smpl_18_joints(base_out)[0].cpu().numpy().astype(np.float64)
            pelvis_0 = base_out['native_joints'][0, 0].cpu().numpy().astype(np.float64)

            if not np.isnan(q[[10, 0]]).any():
                v_torso = q[10] - q[0]
                v_up = 0.35 * np.array([0.0, 0.0, 1.0]) + 0.65 * (v_torso / (np.linalg.norm(v_torso) + 1e-8))
                v_up /= (np.linalg.norm(v_up) + 1e-8)
            elif not np.isnan(q[[15, 12, 5, 1]]).any():
                v_torso = q[[15, 12]].mean(axis=0) - q[[5, 1]].mean(axis=0)
                v_up = 0.35 * np.array([0.0, 0.0, 1.0]) + 0.65 * (v_torso / (np.linalg.norm(v_torso) + 1e-8))
                v_up /= (np.linalg.norm(v_up) + 1e-8)
            else:
                v_up = np.array([0.0, 0.0, 1.0])

            ref_axis = np.array([1.0, 0.0, 0.0]) if abs(v_up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            e1 = ref_axis - np.dot(ref_axis, v_up) * v_up
            e1 /= (np.linalg.norm(e1) + 1e-8)
            e2 = np.cross(v_up, e1)

            # Candidati: 36 angoli uniformi su 360° + stime dirette spalle, anche e media
            cand_lefts = [
                np.cos(ang) * e1 + np.sin(ang) * e2
                for ang in np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
            ]
            lr_vecs = []
            for l_idx, r_idx in [(15, 12), (5, 1)]:
                if not np.isnan(q[[l_idx, r_idx]]).any():
                    v = q[l_idx] - q[r_idx]
                    v_proj = v - np.dot(v, v_up) * v_up
                    n_v = np.linalg.norm(v_proj)
                    if n_v > 1e-4:
                        u_v = v_proj / n_v
                        lr_vecs.append(u_v)
                        cand_lefts.append(u_v)
            if len(lr_vecs) == 2:
                v_avg = lr_vecs[0] + lr_vecs[1]
                if np.linalg.norm(v_avg) > 1e-4:
                    cand_lefts.append(v_avg / np.linalg.norm(v_avg))

            p_rel_all = p - pelvis_0
            q_rig = q[TORSO_RIGID_IDX]
            p_rig = p_rel_all[TORSO_RIGID_IDX]
            valid = ~np.isnan(q_rig).any(axis=-1)

            best_R = None
            best_tvec = None
            best_score = float('inf')

            if valid.sum() >= 3:
                qv = q_rig[valid]
                pv = p_rig[valid]
                sq_sigma = 0.16 ** 2
                for v_left in cand_lefts:
                    v_fwd = np.cross(v_left, v_up)
                    v_fwd /= (np.linalg.norm(v_fwd) + 1e-8)
                    R = np.column_stack([v_left, v_up, v_fwd])
                    p_rot = pv @ R.T
                    tr_med = np.median(qv - p_rot, axis=0)
                    res2 = np.sum((qv - (p_rot + tr_med)) ** 2, axis=-1)
                    score = float(np.mean(res2 / (res2 + sq_sigma)))
                    if score < best_score:
                        best_score = score
                        best_R = R
                        best_tvec = tr_med - pelvis_0

            if best_R is None:
                v_left = cand_lefts[-1]
                v_fwd = np.cross(v_left, v_up)
                v_fwd /= (np.linalg.norm(v_fwd) + 1e-8)
                best_R = np.column_stack([v_left, v_up, v_fwd])
                mu_Q = q[0] if not np.isnan(q[0]).any() else np.nanmean(q, axis=0)
                mu_P_rel = (p[0] if not np.isnan(q[0]).any() else np.nanmean(p, axis=0)) - pelvis_0
                best_tvec = mu_Q - (best_R @ mu_P_rel) - pelvis_0

            rvec, _ = cv2.Rodrigues(best_R)
            return (torch.tensor(rvec.reshape(1, 1, 3), dtype=torch.float32, device=self.device),
                    torch.tensor(best_tvec.reshape(1, 3), dtype=torch.float32, device=self.device))

    def _select_best_rigid_init(self, target_3d_joints, betas, body_pose, go_curr, tr_curr):
        """
        Confronta in forma chiusa (con metrica robusta Geman-McClure) l'inizializzazione
        dal frame corrente (go_curr) con la continuità dal frame precedente
        (prev_params['global_orient']), evitando ribaltamenti e salti a +/- pi.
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
                opt_tr = torch.median(diff, dim=0, keepdim=True).values
                err = geman_mcclure_loss(diff - opt_tr, sigma=0.18).item()
                return err, opt_tr

        err_curr, tr_opt_curr = _eval_candidate(go_curr)
        go_prev = self.prev_params['global_orient'].clone().detach()
        err_prev, tr_opt_prev = _eval_candidate(go_prev)

        if err_prev <= err_curr * 1.15:
            return go_prev, tr_opt_prev
        return go_curr, tr_opt_curr

    # --------------------------------------------------------------------------
    # TERMINI MODULARI DELLA FUNZIONE DI COSTO
    # --------------------------------------------------------------------------

    def _loss_3d_joints_and_limbs(self, s_3d, target_3d_joints, stage):
        """Termine 3D: allineamento giunti (Geman-McClure + SmoothL1) e direzioni ossee."""
        w = self.loss_weights
        t_3d = target_3d_joints[:, :18, :]
        loss_3d = torch.tensor(0.0, device=self.device)

        if stage == 'rigid':
            rt, rs = t_3d[:, RIGID_SUB_IDX], s_3d[:, RIGID_SUB_IDX]
            val = ~torch.isnan(rt)
            if val.any():
                loss_3d = loss_3d + w['rigid_3d'] * geman_mcclure_loss(rs[val] - rt[val], sigma=0.18)
            return loss_3d

        w_diff = (s_3d - t_3d) * self.joint_loss_weights
        val = ~torch.isnan(t_3d)
        if val.any():
            diff = w_diff[val]
            # Huber/SmoothL1 equivalente a MSE puro per errori normali (< 20 cm),
            # lineare solo su outlier evidenti di triangolazione (> 20 cm)
            huber_beta = 0.35
            robust_fine = 2.0 * huber_beta * F.smooth_l1_loss(
                diff, torch.zeros_like(diff), beta=huber_beta
            )
            loss_3d = (
                loss_3d
                + w['joint_3d_gm'] * geman_mcclure_loss(diff, w['joint_3d_gm_sigma'])
                + w['joint_3d_mse'] * robust_fine
            )

        dir_losses = []
        for i, j in LIMB_DIR_PAIRS:
            vt = t_3d[:, j] - t_3d[:, i]
            if not torch.isnan(vt).any():
                ut = F.normalize(vt, dim=-1, eps=1e-6)
                us = F.normalize(s_3d[:, j] - s_3d[:, i], dim=-1, eps=1e-6)
                seg_w = w['limb_dir_foot_scale'] if (i, j) in FOOT_DIR_PAIRS else 1.0
                dir_losses.append(seg_w * torch.mean(torch.sum((us - ut) ** 2, dim=-1)))
        if dir_losses:
            loss_3d = loss_3d + w['limb_dir'] * (sum(dir_losses) / len(dir_losses))

        return loss_3d

    def _loss_ground_contact(self, vertices):
        """Penalizzazione fisica diretta sui 40 vertici più bassi della mesh sotto `ground_plane_z`."""
        w = self.loss_weights
        if self.ground_plane_z is None or w['ground_pen'] <= 0.0:
            return torch.tensor(0.0, device=self.device)
        lowest_z = torch.topk(vertices[:, :, 2], k=40, dim=1, largest=False).values
        ground_pen = F.relu(self.ground_plane_z - lowest_z - w['ground_margin_m']) ** 2
        return w['ground_pen'] * torch.mean(ground_pen)

    def _loss_2d_reprojection(self, s_3d, target_2d_keypoints_list, camera_matrices):
        """Riproiezione 2D multi-vista con pesatura visibilità (v=2 vs v=1) e Geman-McClure."""
        w = self.loss_weights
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
        if not cam_losses:
            return torch.tensor(0.0, device=self.device)
        return w['reproj_2d'] * (sum(cam_losses) / len(cam_losses))

    def _loss_orient_anchor(self, global_orient, global_orient_init_R, stage):
        """Ancoraggio rotazionale su SO(3) immune ai salti di segno +/- pi di Rodrigues."""
        w = self.loss_weights
        anchor_w = w['orient_anchor_rigid'] if stage == 'rigid' else w['orient_anchor_full']
        R_curr = rodrigues_to_rotmat(global_orient)
        return anchor_w * 0.5 * torch.sum((R_curr - global_orient_init_R) ** 2)

    def _loss_pose_priors_and_limits(self, body_pose):
        """Prior biomeccanico L2, stabilizzazione torsionale caviglie e limiti articolari fisiologici."""
        w = self.loss_weights
        limits_loss = compute_anatomical_limits_loss(body_pose) * w['anatomical_limits']
        ankle_pen = torch.sum(body_pose[:, BP_ANKLES, 1:3] ** 2) * w['ankle_prior']
        pose_prior = torch.sum((body_pose ** 2) * self.pose_prior_weights) * w['pose_prior']
        return pose_prior + ankle_pen + limits_loss

    def _loss_temporal_continuity(self, params):
        """
        Continuità temporale tra frame t e t-1:
        - 'huber' (Fase 1 @ 12 FPS): SmoothL1 con peso 2.5x sui giunti distali; frena il
          micro-tremolio statico senza smorzare scatti e salti rapidi.
        - 'l2' (Fase 2 @ 5 FPS): regolarizzazione quadratica leggera uniforme.
        """
        if self.prev_params is None:
            return torch.tensor(0.0, device=self.device)
        w = self.loss_weights
        dp = params['body_pose'] - self.prev_params['body_pose']
        dt = params['transl'] - self.prev_params['transl']

        if self.temporal_loss_mode == 'l2':
            return w['temp_vel_pose'] * torch.mean(dp ** 2) + w['temp_vel_transl'] * torch.mean(dt ** 2)

        beta_p, beta_t = 0.12, 0.06
        pose_vel_loss = torch.mean(
            self.temp_pose_weights
            * (2.0 * beta_p * F.smooth_l1_loss(dp, torch.zeros_like(dp), beta=beta_p, reduction='none'))
        )
        transl_vel_loss = 2.0 * beta_t * F.smooth_l1_loss(dt, torch.zeros_like(dt), beta=beta_t)
        return w['temp_vel_pose'] * pose_vel_loss + w['temp_vel_transl'] * transl_vel_loss

    def compute_loss(self, params, target_3d_joints=None, target_2d_keypoints_list=None,
                     camera_matrices=None, global_orient_init_R=None, stage='full'):
        """
        Funzione di costo complessiva:
        L = L_3D + L_ground + L_2D + L_orient_SO3 + L_pose_prior_limits + L_temporal
        """
        output = self.smpl_wrapper.forward(
            shape_beta=params['betas'], pose_theta=params['body_pose'],
            global_orient=params['global_orient'], transl=params['transl']
        )
        s_3d = self.extract_smpl_18_joints(output)
        loss_total = torch.tensor(0.0, device=self.device)

        if target_3d_joints is not None:
            loss_total = loss_total + self._loss_3d_joints_and_limbs(s_3d, target_3d_joints, stage)
            if stage == 'full':
                loss_total = loss_total + self._loss_ground_contact(output['vertices'])

        if stage == 'full' and target_2d_keypoints_list and camera_matrices:
            loss_total = loss_total + self._loss_2d_reprojection(s_3d, target_2d_keypoints_list, camera_matrices)

        if global_orient_init_R is not None:
            loss_total = loss_total + self._loss_orient_anchor(params['global_orient'], global_orient_init_R, stage)

        if stage == 'full':
            loss_total = loss_total + self._loss_pose_priors_and_limits(params['body_pose'])
            loss_total = loss_total + self._loss_temporal_continuity(params)

        return loss_total

    # --------------------------------------------------------------------------
    # FITTING PER-FRAME (STADIO 1 RIGIDO + STADIO 2 COMPLETO + PROIEZIONE Z >= 0)
    # --------------------------------------------------------------------------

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

        # Stadio 1: Allineamento rigido robusto su ogni frame con 3D valido
        rigid_iters = 50 if is_first_frame else 30
        if has_valid_3d:
            opt_rigid = optim.Adam([{'params': [transl], 'lr': 0.03}, {'params': [global_orient], 'lr': 0.018}])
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
            {'params': [global_orient], 'lr': lr * 0.75}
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
            # Garanzia geometrica esatta: nessun vertice della mesh scende sotto ground_plane_z
            if self.ground_plane_z is not None:
                min_v_z = final_output['vertices'][:, :, 2].min()
                if min_v_z < self.ground_plane_z:
                    transl = transl.detach().clone()
                    transl[:, 2] = transl[:, 2] + (self.ground_plane_z - min_v_z)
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
