import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import cv2

BONE_PAIRS = [
    (12, 13), (13, 14),  # Braccio destro
    (15, 16), (16, 17),  # Braccio sinistro
    (1, 2), (2, 3),      # Gamba destra
    (5, 6), (6, 7)       # Gamba sinistra
]

LIMB_DIR_PAIRS = [
    (0, 9), (9, 10), (10, 11),
    (12, 13), (15, 16), (13, 14), (16, 17),
    (1, 2), (5, 6), (2, 3), (6, 7), (3, 4), (7, 8)
]

RIGID_SUB_IDX = [0, 1, 2, 5, 6, 9, 10, 12, 15]


def geman_mcclure_loss(residual, sigma):
    sq_res = residual ** 2
    sq_sigma = sigma ** 2
    return torch.mean(sq_res / (sq_res + sq_sigma)) * sq_sigma


class SMPLOptimizer:
    """Ottimizzatore SMPL General-Purpose compatto con postura lombare neutra e fisico atletico."""

    def __init__(self, smpl_wrapper, camera_matrices=None):
        self.device = smpl_wrapper.device
        self.smpl_wrapper = smpl_wrapper
        self.camera_matrices = camera_matrices or []

        self.prev_params = None
        self.prev_prev_params = None
        self.calibrated_betas = None

        self.spine_alpha = 0.55
        self.hip_width_scale = 1.15

        # Pesi prior biomeccanico sui 23 giunti di body_pose:
        weights = torch.ones(23, device=self.device)
        weights[[0, 1, 3, 4, 15, 16, 17, 18]] = 0.010  # Arti liberi
        weights[[12, 13]] = 0.05                       # Clavicole mobili
        weights[[2, 5, 8]] = 2.5                       # Colonna lombare/toracica dritta (elimina la pancia da lordosi)
        weights[[11, 14]] = 1.2                        # Collo e testa
        weights[[6, 7]] = 1.4                          # Caviglie
        weights[[19, 20]] = 2.0                        # Polsi
        weights[[9, 10, 21, 22]] = 6.0                 # Estremità
        self.pose_prior_weights = weights.view(1, 23, 1)

        # Pesi sui 18 giunti nella Loss 3D/2D:
        j_weights = torch.ones(18, device=self.device)
        j_weights[[0, 1, 5]] = 1.6    # Bacino e Anche
        j_weights[[2, 3, 6, 7]] = 1.4 # Ginocchia e Caviglie
        j_weights[[4, 8]] = 1.0       # Piedi
        j_weights[9] = 1.1            # Spine
        j_weights[10] = 1.3           # Neck
        j_weights[[12, 15]] = 1.5     # Spalle
        j_weights[[13, 16]] = 1.4     # Gomiti
        j_weights[[14, 17]] = 1.6     # Mani
        self.joint_loss_weights = j_weights.view(1, 18, 1)

    def reset_temporal_state(self):
        self.prev_params = None
        self.prev_prev_params = None
        self.calibrated_betas = None

    def project_joints_to_2d(self, joints_3d, camera_matrix):
        ones = torch.ones((joints_3d.shape[0], joints_3d.shape[1], 1), device=self.device)
        homog = torch.cat([joints_3d, ones], dim=-1)
        if camera_matrix.ndim == 2:
            camera_matrix = camera_matrix.unsqueeze(0)
        proj = torch.matmul(camera_matrix, homog.transpose(1, 2))
        return (proj[:, :2, :] / (proj[:, 2:3, :] + 1e-8)).transpose(1, 2)

    def _extract_smpl_18_joints(self, smpl_output):
        cj = smpl_output['coco_joints']
        nj = smpl_output['native_joints']

        # Bilanciamento antero-posteriore delle anche per mantenere il bacino verticale
        r_hip_b = 0.60 * cj[:, 12, :] + 0.40 * nj[:, 2, :]
        l_hip_b = 0.60 * cj[:, 11, :] + 0.40 * nj[:, 1, :]
        hip_mid_b = 0.50 * (r_hip_b + l_hip_b)

        r_sh = 0.78 * cj[:, 6, :] + 0.22 * nj[:, 17, :]
        l_sh = 0.78 * cj[:, 5, :] + 0.22 * nj[:, 16, :]
        neck = 0.55 * nj[:, 12, :] + 0.45 * (0.50 * (r_sh + l_sh))

        torso_dir = F.normalize(neck - hip_mid_b, dim=-1, eps=1e-6)

        hips_center = hip_mid_b + 0.025 * torso_dir
        half_hip_vec = 0.50 * (r_hip_b - l_hip_b) * self.hip_width_scale
        r_hip = hips_center + half_hip_vec
        l_hip = hips_center - half_hip_vec

        # 09:Spine allineato sull'asse centrale Hips->Neck (senza offset posteriore che inarca la pancia)
        spine_joint = (1.0 - self.spine_alpha) * hips_center + self.spine_alpha * neck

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

    def _align_joints(self, target_tensor, smpl_output):
        aligned_smpl = self._extract_smpl_18_joints(smpl_output) if isinstance(smpl_output, dict) else smpl_output
        return target_tensor[:, :18, :], aligned_smpl

    def calibrate_shape_from_sequence(self, all_skeletons_3d_np):
        """Calibra spine_alpha, larghezza anche e statura (beta_0) con addome piatto atletico."""
        seq_np = np.array(all_skeletons_3d_np, dtype=np.float32)

        valid_torso = ~np.isnan(seq_np[:, [0, 9, 10], :]).any(axis=(1, 2))
        if valid_torso.sum() >= 3:
            v_hn = seq_np[valid_torso, 10, :] - seq_np[valid_torso, 0, :]
            v_hs = seq_np[valid_torso, 9, :] - seq_np[valid_torso, 0, :]
            self.spine_alpha = float(np.clip(np.median(np.sum(v_hs * v_hn, axis=-1) / (np.sum(v_hn ** 2, axis=-1) + 1e-8)), 0.20, 0.85))

        seq_tensor = torch.tensor(seq_np, dtype=torch.float32, device=self.device)
        median_bones = {}
        for i, j in BONE_PAIRS:
            vecs = seq_tensor[:, i, :] - seq_tensor[:, j, :]
            valid = ~torch.isnan(vecs).any(dim=-1)
            if valid.sum() >= 3:
                median_bones[(i, j)] = torch.median(torch.norm(vecs[valid], dim=-1)).detach()

        # Profilo atletico bilanciato (70% dei coefficienti di snellimento addominale):
        # elimina la pancia del template CAESAR senza rendere gli arti troppo magri
        betas = torch.zeros(1, 10, device=self.device)
        betas[0, 1:5] = torch.tensor([1.80, -0.58, 0.20, -0.22], device=self.device)

        if median_bones:
            beta_0 = torch.zeros(1, 1, device=self.device, requires_grad=True)
            opt_b = optim.Adam([beta_0], lr=0.04)
            for _ in range(45):
                opt_b.zero_grad()
                curr_b = betas.clone()
                curr_b[:, 0:1] = beta_0
                _, smpl_j = self._align_joints(seq_tensor[:1], self.smpl_wrapper.forward(shape_beta=curr_b))
                loss_b = sum((torch.norm(smpl_j[0, i] - smpl_j[0, j]) - t_len) ** 2 for (i, j), t_len in median_bones.items())
                (loss_b + 0.05 * (beta_0 ** 2).sum()).backward()
                opt_b.step()
            betas[:, 0:1] = beta_0.detach().clamp(-1.2, 1.2)

        valid_hips = ~np.isnan(seq_np[:, [1, 5], :]).any(axis=(1, 2))
        if valid_hips.sum() >= 3:
            target_hip_w = float(np.median(np.linalg.norm(seq_np[valid_hips, 1, :] - seq_np[valid_hips, 5, :], axis=-1)))
            with torch.no_grad():
                out = self.smpl_wrapper.forward(shape_beta=betas)
                r_hb = 0.60 * out['coco_joints'][0, 12] + 0.40 * out['native_joints'][0, 2]
                l_hb = 0.60 * out['coco_joints'][0, 11] + 0.40 * out['native_joints'][0, 1]
                self.hip_width_scale = float(np.clip(target_hip_w / (torch.norm(r_hb - l_hb).item() + 1e-8), 0.85, 1.45))

        self.calibrated_betas = betas.detach().clone()
        print(f"[OK] Calibrazione completata: betas={np.round(betas[0, :5].cpu().numpy(), 2)}, "
              f"spine_alpha={self.spine_alpha:.2f}, hip_width_scale={self.hip_width_scale:.2f}")

    def _init_anatomical_frame(self, target_3d_joints):
        with torch.no_grad():
            betas = self.calibrated_betas if self.calibrated_betas is not None else torch.zeros(1, 10, device=self.device)
            base_out = self.smpl_wrapper.forward(shape_beta=betas)
            aligned_target, aligned_base = self._align_joints(target_3d_joints, base_out)

            q = aligned_target[0].cpu().numpy()
            p = aligned_base[0].cpu().numpy()
            pelvis_0 = base_out['native_joints'][0, 0].cpu().numpy()

            if not np.isnan(q[[15, 12, 5, 1]]).any():
                v_torso = q[[15, 12]].mean(axis=0) - q[[5, 1]].mean(axis=0)
                v_up = 0.45 * np.array([0.0, 0.0, 1.0]) + 0.55 * (v_torso / (np.linalg.norm(v_torso) + 1e-8))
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

    def compute_loss(self, params, target_3d_joints=None, target_2d_keypoints_list=None,
                     camera_matrices=None, global_orient_init=None, stage='full'):
        output = self.smpl_wrapper.forward(
            shape_beta=params['betas'], pose_theta=params['body_pose'],
            global_orient=params['global_orient'], transl=params['transl']
        )
        loss_total = torch.tensor(0.0, device=self.device)

        if target_3d_joints is not None:
            t_3d, s_3d = self._align_joints(target_3d_joints, output)
            if stage == 'rigid':
                rt, rs = t_3d[:, RIGID_SUB_IDX], s_3d[:, RIGID_SUB_IDX]
                val = ~torch.isnan(rt)
                if val.any():
                    loss_total = loss_total + 60.0 * torch.mean((rs[val] - rt[val]) ** 2)
            else:
                w_diff = (s_3d - t_3d) * self.joint_loss_weights
                val = ~torch.isnan(t_3d)
                if val.any():
                    diff = w_diff[val]
                    loss_total = loss_total + 45.0 * geman_mcclure_loss(diff, 0.14) + 50.0 * torch.mean(diff ** 2)

                dir_losses = []
                for idx, (i, j) in enumerate(LIMB_DIR_PAIRS):
                    vt = t_3d[:, j] - t_3d[:, i]
                    if not torch.isnan(vt).any():
                        ut = F.normalize(vt, dim=-1, eps=1e-6)
                        us = F.normalize(s_3d[:, j] - s_3d[:, i], dim=-1, eps=1e-6)
                        dir_losses.append((0.6 if idx >= 11 else 1.0) * torch.mean(torch.sum((us - ut) ** 2, dim=-1)))
                if dir_losses:
                    loss_total = loss_total + 3.5 * (sum(dir_losses) / len(dir_losses))

        if stage == 'full' and target_2d_keypoints_list and camera_matrices:
            s_3d = self._extract_smpl_18_joints(output)
            cam_losses = []
            for cam_idx, P_mat in enumerate(camera_matrices):
                if cam_idx < len(target_2d_keypoints_list) and target_2d_keypoints_list[cam_idx] is not None:
                    t_2d = target_2d_keypoints_list[cam_idx][:, :18, :]
                    w_diff_2d = (self.project_joints_to_2d(s_3d, P_mat) - t_2d) * self.joint_loss_weights
                    val_2d = ~torch.isnan(t_2d)
                    if val_2d.any():
                        cam_losses.append(geman_mcclure_loss(w_diff_2d[val_2d], sigma=25.0))
            if cam_losses:
                loss_total = loss_total + 0.004 * (sum(cam_losses) / len(cam_losses))

        if global_orient_init is not None:
            anchor_w = 1.5 if stage == 'rigid' else 0.12
            loss_total = loss_total + anchor_w * torch.sum((params['global_orient'] - global_orient_init) ** 2)

        if stage == 'full':
            bp = params['body_pose']
            knee_pen = F.relu(-bp[:, [3, 4], 0] - 0.05) ** 2 + 0.5 * (bp[:, [3, 4], 1:3] ** 2).sum(dim=-1)
            elbow_pen = F.relu(bp[:, 17, 1] - 0.08) ** 2 + F.relu(-bp[:, 18, 1] - 0.08) ** 2
            # Impedisce l'iperlordosi lombare (estensione all'indietro di Spine1 che spinge fuori l'addome)
            lordosis_pen = (bp[:, 2, 0] ** 2) * 3.0
            limits_loss = (torch.mean(knee_pen) + torch.mean(elbow_pen) + torch.mean(lordosis_pen)) * 5.0
            ankle_pen = torch.sum(bp[:, [6, 7], 1:3] ** 2) * 3.0
            loss_total = loss_total + torch.sum((bp ** 2) * self.pose_prior_weights) * 0.018 + ankle_pen + limits_loss

            if self.prev_params is not None:
                loss_total = loss_total + (
                    0.25 * torch.mean((bp - self.prev_params['body_pose']) ** 2) +
                    0.18 * torch.mean((params['transl'] - self.prev_params['transl']) ** 2) +
                    0.18 * torch.mean((params['global_orient'] - self.prev_params['global_orient']) ** 2)
                )
                if self.prev_prev_params is not None:
                    acc_p = bp - 2.0 * self.prev_params['body_pose'] + self.prev_prev_params['body_pose']
                    acc_t = params['transl'] - 2.0 * self.prev_params['transl'] + self.prev_prev_params['transl']
                    loss_total = loss_total + 0.8 * torch.mean(acc_p ** 2) + 1.0 * torch.mean(acc_t ** 2)

        return loss_total

    def fit(self, target_3d_joints=None, target_2d_keypoints_list=None, camera_matrices=None, num_iters=150, lr=0.012):
        global_orient_init, transl_init = (self._init_anatomical_frame(target_3d_joints) if target_3d_joints is not None
                                           else (None, torch.zeros(1, 3, device=self.device)))
        betas = (self.calibrated_betas.clone().detach() if self.calibrated_betas is not None
                 else torch.zeros(1, 10, device=self.device)).requires_grad_(False)

        if self.prev_params is not None:
            body_pose = self.prev_params['body_pose'].clone().detach().requires_grad_(True)
            global_orient = self.prev_params['global_orient'].clone().detach().requires_grad_(True)
            transl = self.prev_params['transl'].clone().detach().requires_grad_(True)
        else:
            body_pose = torch.zeros(1, 23, 3, device=self.device, requires_grad=True)
            global_orient = (global_orient_init.clone().detach() if global_orient_init is not None
                             else torch.zeros(1, 1, 3, device=self.device)).requires_grad_(True)
            transl = transl_init.clone().detach().requires_grad_(True)

            opt_rigid = optim.Adam([{'params': [transl], 'lr': 0.02}, {'params': [global_orient], 'lr': 0.006}])
            for _ in range(35):
                opt_rigid.zero_grad()
                self.compute_loss(
                    {'betas': betas, 'body_pose': body_pose, 'global_orient': global_orient, 'transl': transl},
                    target_3d_joints=target_3d_joints, global_orient_init=global_orient_init, stage='rigid'
                ).backward()
                opt_rigid.step()

        opt_full = optim.Adam([
            {'params': [body_pose], 'lr': lr},
            {'params': [transl], 'lr': lr * 0.8},
            {'params': [global_orient], 'lr': lr * 0.6}
        ])

        prev_loss, stable_steps = float('inf'), 0
        for it in range(min(num_iters, 150)):
            opt_full.zero_grad()
            loss = self.compute_loss(
                {'betas': betas, 'body_pose': body_pose, 'global_orient': global_orient, 'transl': transl},
                target_3d_joints=target_3d_joints, target_2d_keypoints_list=target_2d_keypoints_list,
                camera_matrices=camera_matrices, global_orient_init=global_orient_init, stage='full'
            )
            loss.backward()
            opt_full.step()

            if abs(prev_loss - loss.item()) < 1e-5:
                stable_steps += 1
                if stable_steps >= 10 and it > 55:
                    break
            else:
                stable_steps = 0
            prev_loss = loss.item()

        with torch.no_grad():
            final_output = self.smpl_wrapper.forward(
                shape_beta=betas, pose_theta=body_pose, global_orient=global_orient, transl=transl
            )

        self.prev_prev_params = self.prev_params
        self.prev_params = {
            'betas': betas.detach().clone(),
            'body_pose': body_pose.detach().clone(),
            'global_orient': global_orient.detach().clone(),
            'transl': transl.detach().clone()
        }
        return final_output, self.prev_params