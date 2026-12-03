import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from optimizer import (
    BP_ARMS_ALL,
    BP_COLLARS,
    BP_LOWER_BODY,
    BP_TORSO_HEAD,
    SMPLOptimizer,
    compute_anatomical_limits_loss,
)

# ==============================================================================
# CONFIGURAZIONE CENTRALIZZATA DEL MODULO ANTI-COLLISIONE (SOLO FASE 2)
# ==============================================================================
COLLISION_CONFIG = {
    'broadphase_dist_m':      1.50,  # Distanza massima bacino-bacino per controllo collisione (m)
    'min_penetration_m':      0.005, # Soglia minima di compenetrazione per attivare il raffinamento (5 mm)
    'margin_m':               0.010, # Margine extra (1.0 cm) per compensare lo spessore superficiale della mesh
    'num_iters':             55,     # Iterazioni Adam per frame con contatti attivi
    'lr':                     0.011, # Learning rate su body_pose
    'w_collision':          480.0,   # Spinta repulsiva decisa per azzerare l'ultimo 1-2 cm residuo
    'w_pose_anchor':          4.0,   # Ancoraggio stretto a body_pose originale (colonna/gambe restano rigide)
    'w_joint_3d_degrad':     12.0,   # Penalizza solo il peggioramento rispetto a filtered_3d_per_player
    'w_joint_3d_stay':        3.0,   # Ancoraggio euclideo leggero alla posizione 3D iniziale SMPL
    'w_anatomical_limits':    4.0,   # Limiti articolari fisiologici (importati da optimizer.py)
    'w_ground_pen':         220.0,   # Vincolo pavimento Z >= ground_plane_z sui 40 vertici più bassi
    'max_delta_arm_rad':      0.25,  # Limite L2 per giunto su spalle/gomiti/polsi (~14.3°)
    'max_delta_clav_rad':     0.11,  # Limite L2 per giunto su clavicole (~6.3°)
    'max_delta_spine_rad':    0.03,  # Colonna/collo/testa quasi bloccati (~1.7°)
    'max_delta_leg_rad':      0.05,  # Arti inferiori rigidi (~2.9°)
    'ground_plane_z':         0.0,   # Quota del parquet nel sistema World (metri)
}

CAP_NAMES = [
    'TorsoL', 'TorsoR', 'Head',
    'ArmL', 'ForeL', 'ArmR', 'ForeR',
    'ThighL', 'ShinL', 'ThighR', 'ShinR',
]

# Raggi adimensionali (frazione della statura H in T-pose) aderenti alla sezione SMPL reale:
# - Tronco: 2 capsule interne (~10 cm a H=1.90m, coppia Torso-Torso disattivata)
# - Braccia/Avambracci: ~5.5 cm / ~4.4 cm a H=1.90m (evita falsi contatti su sfioramenti leciti)
CAPSULE_RADIUS_RATIOS = [
    0.053,  # 0: Tronco sinistro
    0.053,  # 1: Tronco destro
    0.050,  # 2: Testa
    0.029,  # 3: Braccio sinistro (Spalla -> Gomito)
    0.023,  # 4: Avambraccio/Mano sinistra (Gomito -> Mano)
    0.029,  # 5: Braccio destro (Spalla -> Gomito)
    0.023,  # 6: Avambraccio/Mano destra (Gomito -> Mano)
    0.040,  # 7: Coscia sinistra (Anca -> Ginocchio)
    0.026,  # 8: Gamba sinistra (Ginocchio -> Caviglia)
    0.040,  # 9: Coscia destra (Anca -> Ginocchio)
    0.026,  # 10: Gamba destra (Ginocchio -> Caviglia)
]


def _segment_to_segment_distance(a0, a1, b0, b1, eps=1e-7):
    """
    Calcola in modo vettorizzato e differenziabile la distanza minima euclidea tra
    tutte le coppie di segmenti 3D (a0[i]->a1[i]) e (b0[j]->b1[j]).
    """
    u = a1 - a0          # [M, 3]
    v = b1 - b0          # [N, 3]

    u_e = u.unsqueeze(1)
    v_e = v.unsqueeze(0)
    w0 = a0.unsqueeze(1) - b0.unsqueeze(0)

    a = torch.sum(u_e * u_e, dim=-1).clamp(min=eps)  # [M, 1]
    b = torch.sum(u_e * v_e, dim=-1)                 # [M, N]
    c = torch.sum(v_e * v_e, dim=-1).clamp(min=eps)  # [1, N]
    d = torch.sum(u_e * w0, dim=-1)                  # [M, N]
    e = torch.sum(v_e * w0, dim=-1)                  # [M, N]

    denom = a * c - b * b                            # [M, N]
    parallel = denom < 1e-6

    s_unclamped = torch.where(
        parallel,
        torch.zeros_like(denom),
        (b * e - c * d) / denom.clamp(min=1e-6)
    )
    t_unclamped = torch.where(
        parallel,
        e / c,
        (a * e - b * d) / denom.clamp(min=1e-6)
    )

    s_in = s_unclamped.clamp(0.0, 1.0)
    t_in = t_unclamped.clamp(0.0, 1.0)

    t_s0 = (e / c).clamp(0.0, 1.0)
    t_s1 = ((b + e) / c).clamp(0.0, 1.0)
    s_t0 = (-d / a).clamp(0.0, 1.0)
    s_t1 = ((b - d) / a).clamp(0.0, 1.0)

    cand_s = torch.stack([s_in, torch.zeros_like(t_s0), torch.ones_like(t_s1), s_t0, s_t1], dim=-1)
    cand_t = torch.stack([t_in, t_s0, t_s1, torch.zeros_like(s_t0), torch.ones_like(s_t1)], dim=-1)

    diff = (
        w0.unsqueeze(-2)
        + cand_s.unsqueeze(-1) * u_e.unsqueeze(-2)
        - cand_t.unsqueeze(-1) * v_e.unsqueeze(-2)
    )  # [M, N, 5, 3]
    dist_sq = torch.sum(diff * diff, dim=-1)         # [M, N, 5]
    min_dist_sq = torch.min(dist_sq, dim=-1).values  # [M, N]
    return torch.sqrt(min_dist_sq + eps)


def _clamp_joint_delta_norm(delta_bp, max_norm):
    """Proietta la norma L2 del vettore di rotazione di ogni giunto entro `max_norm`."""
    norms = torch.norm(delta_bp, dim=-1, keepdim=True).clamp(min=1e-8)
    scale = torch.clamp(max_norm / norms, max=1.0)
    return delta_bp * scale


def extract_anatomical_capsules(native_joints, height_m):
    """
    Estrae gli 11 segmenti anatomici (p0, p1) e i rispettivi raggi proporzionali
    alla statura `height_m` a partire dai 24 giunti nativi SMPL (`[1, 24+, 3]`).
    """
    j = native_joints[0]
    dev = j.device
    dt = j.dtype

    # Tronco modellato con due capsule interne allineate alla cassa toracica
    l_torso_bot = 0.65 * j[0] + 0.35 * j[1]
    l_torso_top = 0.65 * j[9] + 0.35 * j[16]
    r_torso_bot = 0.65 * j[0] + 0.35 * j[2]
    r_torso_top = 0.65 * j[9] + 0.35 * j[17]

    # Testa centrata tra collo e sommità del cranio
    head_dir = j[15] - j[12]
    head_bot = 0.55 * j[12] + 0.45 * j[15]
    head_top = j[15] + 0.35 * head_dir

    p0 = torch.stack([
        l_torso_bot,  # 0: Tronco SX
        r_torso_bot,  # 1: Tronco DX
        head_bot,     # 2: Testa
        j[16],        # 3: Braccio SX
        j[18],        # 4: Avambraccio/Mano SX
        j[17],        # 5: Braccio DX
        j[19],        # 6: Avambraccio/Mano DX
        j[1],         # 7: Coscia SX
        j[4],         # 8: Gamba SX
        j[2],         # 9: Coscia DX
        j[5],         # 10: Gamba DX
    ], dim=0)

    p1 = torch.stack([
        l_torso_top,  # 0: Tronco SX
        r_torso_top,  # 1: Tronco DX
        head_top,     # 2: Testa
        j[18],        # 3: Braccio SX
        j[22],        # 4: Avambraccio/Mano SX
        j[19],        # 5: Braccio DX
        j[23],        # 6: Avambraccio/Mano DX
        j[4],         # 7: Coscia SX
        j[7],         # 8: Gamba SX
        j[5],         # 9: Coscia DX
        j[8],         # 10: Gamba DX
    ], dim=0)

    radii = torch.tensor(CAPSULE_RADIUS_RATIOS, device=dev, dtype=dt) * float(height_m)
    return p0, p1, radii


class CollisionResolver:
    """
    Modulo di post-processing anti-compenetrazione inter-persona per scene multi-giocatore:
    - opera per-frame sui soli giocatori effettivamente in collisione;
    - ottimizza esclusivamente `body_pose` con trust-region stretto sulla norma L2 per giunto;
    - esclude la repulsione tronco-tronco (non risolvibile senza transl) per non piegare la schiena;
    - mantiene invariati i giunti non in contatto e garantisce Z >= ground_plane_z sui vertici.
    """

    def __init__(self, smpl_wrapper, config=None):
        self.smpl_wrapper = smpl_wrapper
        self.device = smpl_wrapper.device
        self.cfg = dict(COLLISION_CONFIG)
        if config:
            self.cfg.update(config)

        self._joint_extractor = SMPLOptimizer(smpl_wrapper)

        # Maschera 11x11 sulle coppie di capsule:
        # disattiva Torso-Torso ({0,1} x {0,1}) per non piegare le colonne su contatti spalla-spalla
        pair_mask = torch.ones((len(CAP_NAMES), len(CAP_NAMES)), dtype=torch.float32, device=self.device)
        pair_mask[0:2, 0:2] = 0.0
        self.pair_mask = pair_mask

        # Limiti massimi in norma L2 (radianti) per ciascuno dei 23 giunti di body_pose
        max_delta = torch.full((23,), float(self.cfg['max_delta_spine_rad']), device=self.device)
        max_delta[BP_ARMS_ALL] = float(self.cfg['max_delta_arm_rad'])
        max_delta[BP_COLLARS] = float(self.cfg['max_delta_clav_rad'])
        max_delta[BP_TORSO_HEAD] = float(self.cfg['max_delta_spine_rad'])
        max_delta[BP_LOWER_BODY] = float(self.cfg['max_delta_leg_rad'])
        self.max_delta_pose = max_delta.view(1, 23, 1)

        # Pesi relativi dell'ancoraggio a body_pose_init (colonna e gambe molto rigide)
        anchor_w = torch.ones(23, device=self.device)
        anchor_w[BP_ARMS_ALL] = 0.70
        anchor_w[BP_COLLARS] = 2.50
        anchor_w[BP_TORSO_HEAD] = 6.00
        anchor_w[BP_LOWER_BODY] = 5.00
        self.pose_anchor_weights = anchor_w.view(1, 23, 1)

        self.lower_body_idx = list(BP_LOWER_BODY)

    def _compute_player_height(self, betas_np):
        """Calcola la statura in T-pose del giocatore dai suoi betas calibrati."""
        with torch.no_grad():
            b = torch.tensor(betas_np, dtype=torch.float32, device=self.device).view(1, 10)
            out0 = self.smpl_wrapper.forward(shape_beta=b)
            v = out0['vertices'][0]
            return float((v[:, 1].max() - v[:, 1].min()).clamp(min=1.0).item())

    def _pairwise_penetration(self, cap_a, cap_b, margin_m=0.0):
        p0_a, p1_a, r_a = cap_a
        p0_b, p1_b, r_b = cap_b
        dists = _segment_to_segment_distance(p0_a, p1_a, p0_b, p1_b)
        min_sep = r_a.unsqueeze(1) + r_b.unsqueeze(0) + margin_m
        return F.relu(min_sep - dists) * self.pair_mask

    def _resolve_frame(
        self,
        frame_key,
        active_players,
        scene_parameters,
        topology_per_player,
        filtered_3d_per_player,
        heights_per_player,
    ):
        """Rileva e risolve le compenetrazioni su un singolo frame temporale."""
        cfg = self.cfg
        broadphase = float(cfg['broadphase_dist_m'])
        min_pen = float(cfg['min_penetration_m'])
        margin = float(cfg['margin_m'])
        ground_z = cfg['ground_plane_z']

        # 1. Forward iniziale senza gradiente per rilevare le coppie in collisione
        init_caps = {}
        init_pelvis = {}
        init_min_z = {}
        init_s18 = {}
        with torch.no_grad():
            for pl in active_players:
                p = scene_parameters[pl][frame_key]
                out = self.smpl_wrapper.forward(
                    shape_beta=torch.tensor(p['betas'], dtype=torch.float32, device=self.device),
                    pose_theta=torch.tensor(p['body_pose'], dtype=torch.float32, device=self.device),
                    global_orient=torch.tensor(p['global_orient'], dtype=torch.float32, device=self.device),
                    transl=torch.tensor(p['transl'], dtype=torch.float32, device=self.device),
                )
                init_caps[pl] = extract_anatomical_capsules(out['native_joints'], heights_per_player[pl])
                init_pelvis[pl] = out['native_joints'][0, 0]
                init_min_z[pl] = float(out['vertices'][0, :, 2].min().item())
                self._joint_extractor.set_topology_state(topology_per_player.get(pl))
                init_s18[pl] = self._joint_extractor.extract_smpl_18_joints(out).detach()

        colliding_pairs = []
        pair_details = []
        max_pen_before = 0.0
        for i in range(len(active_players)):
            pl_a = active_players[i]
            for j in range(i + 1, len(active_players)):
                pl_b = active_players[j]
                if torch.norm(init_pelvis[pl_a] - init_pelvis[pl_b]).item() > broadphase:
                    continue
                pen_mat = self._pairwise_penetration(init_caps[pl_a], init_caps[pl_b], margin_m=0.0)
                pair_max, flat_idx = torch.max(pen_mat.view(-1), dim=0)
                pair_max_val = float(pair_max.item())
                if pair_max_val >= min_pen:
                    ia, ib = divmod(int(flat_idx.item()), len(CAP_NAMES))
                    colliding_pairs.append((pl_a, pl_b))
                    pair_details.append(f"{pl_a}-{pl_b}({CAP_NAMES[ia]}/{CAP_NAMES[ib]}:{pair_max_val*100:.1f}cm)")
                    max_pen_before = max(max_pen_before, pair_max_val)

        if not colliding_pairs:
            return 0, 0.0, 0.0, ""

        # 2. Prepara i tensori ottimizzabili: SOLO body_pose per i giocatori coinvolti
        involved_players = sorted({pl for pair in colliding_pairs for pl in pair})

        fixed_betas = {}
        fixed_go = {}
        fixed_transl = {}
        bp_init = {}
        bp_opt = {}
        target_3d = {}
        init_dist_3d = {}
        valid_3d_mask = {}

        for pl in involved_players:
            p = scene_parameters[pl][frame_key]
            fixed_betas[pl] = torch.tensor(p['betas'], dtype=torch.float32, device=self.device)
            fixed_go[pl] = torch.tensor(p['global_orient'], dtype=torch.float32, device=self.device)
            fixed_transl[pl] = torch.tensor(p['transl'], dtype=torch.float32, device=self.device)
            bp0 = torch.tensor(p['body_pose'], dtype=torch.float32, device=self.device)
            bp_init[pl] = bp0.clone().detach()
            bp_opt[pl] = bp0.clone().detach().requires_grad_(True)

            gt_arr = None
            if filtered_3d_per_player and pl in filtered_3d_per_player and frame_key in filtered_3d_per_player[pl]:
                gt_arr = np.asarray(filtered_3d_per_player[pl][frame_key], dtype=np.float32)[:18]
            if gt_arr is not None:
                t3d = torch.tensor(gt_arr, dtype=torch.float32, device=self.device).unsqueeze(0)
                v_mask = ~torch.isnan(t3d).any(dim=-1)
                target_3d[pl] = t3d
                valid_3d_mask[pl] = v_mask
                with torch.no_grad():
                    init_dist_3d[pl] = torch.norm(init_s18[pl][v_mask] - t3d[v_mask], dim=-1).detach()
            else:
                target_3d[pl] = None
                valid_3d_mask[pl] = None
                init_dist_3d[pl] = None

        # 3. Micro-ottimizzazione congiunta su body_pose con proiezione L2 nel trust-region
        opt = optim.Adam([bp_opt[pl] for pl in involved_players], lr=float(cfg['lr']))
        num_iters = int(cfg['num_iters'])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_iters, eta_min=float(cfg['lr']) * 0.2)

        with torch.enable_grad():
            for _ in range(num_iters):
                opt.zero_grad()

                capsules = {}
                loss_total = torch.tensor(0.0, device=self.device)

                for pl in involved_players:
                    out = self.smpl_wrapper.forward(
                        shape_beta=fixed_betas[pl],
                        pose_theta=bp_opt[pl],
                        global_orient=fixed_go[pl],
                        transl=fixed_transl[pl],
                    )
                    capsules[pl] = extract_anatomical_capsules(out['native_joints'], heights_per_player[pl])

                    # Ancoraggio stretto a body_pose originale
                    delta_bp = bp_opt[pl] - bp_init[pl]
                    loss_anchor = torch.sum((delta_bp ** 2) * self.pose_anchor_weights)
                    loss_total = loss_total + float(cfg['w_pose_anchor']) * loss_anchor

                    # Ancoraggio 3D: penalizza lo spostamento dalla posa SMPL iniziale e il
                    # peggioramento rispetto allo scheletro 3D triangolato (zero deriva sui giunti liberi)
                    self._joint_extractor.set_topology_state(topology_per_player.get(pl))
                    s18 = self._joint_extractor.extract_smpl_18_joints(out)
                    loss_total = loss_total + float(cfg['w_joint_3d_stay']) * torch.sum((s18 - init_s18[pl]) ** 2)

                    t3d = target_3d[pl]
                    if t3d is not None and valid_3d_mask[pl].any():
                        vm = valid_3d_mask[pl]
                        curr_dist = torch.norm(s18[vm] - t3d[vm], dim=-1)
                        degrad = F.relu(curr_dist - init_dist_3d[pl])
                        loss_total = loss_total + float(cfg['w_joint_3d_degrad']) * torch.sum(degrad ** 2)

                    # Limiti articolari fisiologici (funzione condivisa con optimizer.py)
                    loss_total = loss_total + float(cfg['w_anatomical_limits']) * compute_anatomical_limits_loss(bp_opt[pl])

                    # Vincolo pavimento Z >= ground_plane_z sui 40 vertici più bassi della mesh
                    if ground_z is not None and float(cfg['w_ground_pen']) > 0.0:
                        lowest_z = torch.topk(out['vertices'][:, :, 2], k=40, dim=1, largest=False).values
                        g_pen = F.relu(float(ground_z) - lowest_z) ** 2
                        loss_total = loss_total + float(cfg['w_ground_pen']) * torch.mean(g_pen)

                # Penalità repulsiva inter-persona sulle coppie in collisione (escluso Torso-Torso)
                coll_loss = torch.tensor(0.0, device=self.device)
                for pl_a, pl_b in colliding_pairs:
                    pen_mat = self._pairwise_penetration(capsules[pl_a], capsules[pl_b], margin_m=margin)
                    coll_loss = coll_loss + torch.sum(pen_mat ** 2)
                loss_total = loss_total + float(cfg['w_collision']) * coll_loss

                loss_total.backward()
                opt.step()
                scheduler.step()

                # Limite stretto sulla norma L2 dello spostamento angolare di ciascun giunto
                with torch.no_grad():
                    for pl in involved_players:
                        delta = _clamp_joint_delta_norm(bp_opt[pl] - bp_init[pl], self.max_delta_pose)
                        bp_opt[pl].copy_(bp_init[pl] + delta)

        # 4. Verifica finale vincolo pavimento Z >= ground_plane_z (agendo solo su body_pose)
        with torch.no_grad():
            if ground_z is not None:
                for pl in involved_players:
                    out_chk = self.smpl_wrapper.forward(
                        shape_beta=fixed_betas[pl],
                        pose_theta=bp_opt[pl],
                        global_orient=fixed_go[pl],
                        transl=fixed_transl[pl],
                    )
                    cur_min_z = float(out_chk['vertices'][0, :, 2].min().item())
                    safe_floor = min(float(ground_z), init_min_z[pl])
                    if cur_min_z < safe_floor - 1e-4:
                        lo, hi = 0.0, 1.0
                        best_bp = bp_opt[pl].clone()
                        best_bp[:, self.lower_body_idx, :] = bp_init[pl][:, self.lower_body_idx, :]
                        for _ in range(8):
                            mid = 0.5 * (lo + hi)
                            cand = bp_opt[pl].clone()
                            cand[:, self.lower_body_idx, :] = (
                                bp_init[pl][:, self.lower_body_idx, :]
                                + mid * (bp_opt[pl][:, self.lower_body_idx, :] - bp_init[pl][:, self.lower_body_idx, :])
                            )
                            out_m = self.smpl_wrapper.forward(
                                shape_beta=fixed_betas[pl],
                                pose_theta=cand,
                                global_orient=fixed_go[pl],
                                transl=fixed_transl[pl],
                            )
                            if float(out_m['vertices'][0, :, 2].min().item()) >= safe_floor - 1e-4:
                                best_bp = cand
                                lo = mid
                            else:
                                hi = mid
                        bp_opt[pl].copy_(best_bp)

            # Calcolo penetrazione residua e aggiornamento in-place di scene_parameters
            final_caps = {}
            for pl in involved_players:
                out_f = self.smpl_wrapper.forward(
                    shape_beta=fixed_betas[pl],
                    pose_theta=bp_opt[pl],
                    global_orient=fixed_go[pl],
                    transl=fixed_transl[pl],
                )
                final_caps[pl] = extract_anatomical_capsules(out_f['native_joints'], heights_per_player[pl])
                orig_arr = scene_parameters[pl][frame_key]['body_pose']
                scene_parameters[pl][frame_key]['body_pose'] = (
                    bp_opt[pl].detach().cpu().numpy().astype(orig_arr.dtype).reshape(orig_arr.shape)
                )

            max_pen_after = 0.0
            for pl_a, pl_b in colliding_pairs:
                pen_mat = self._pairwise_penetration(final_caps[pl_a], final_caps[pl_b], margin_m=0.0)
                max_pen_after = max(max_pen_after, float(pen_mat.max().item()))

        return len(colliding_pairs), max_pen_before, max_pen_after, ", ".join(pair_details)

    def resolve_scene(
        self,
        scene_parameters,
        topology_per_player,
        filtered_3d_per_player,
        sorted_frames,
        sorted_players,
    ):
        """
        Esegue la risoluzione anti-collisione su tutti i frame della scena,
        aggiornando direttamente `body_pose` in `scene_parameters`.
        """
        heights_per_player = {}
        for pl in sorted_players:
            p_frames = scene_parameters.get(pl, {})
            if p_frames:
                first_fk = next(iter(p_frames))
                heights_per_player[pl] = self._compute_player_height(p_frames[first_fk]['betas'])

        total_pairs = 0
        affected_frames = 0

        for f_key in sorted_frames:
            active_players = [
                pl for pl in sorted_players
                if pl in scene_parameters and f_key in scene_parameters[pl]
            ]
            if len(active_players) < 2:
                continue

            n_pairs, pen_before, pen_after, details = self._resolve_frame(
                frame_key=f_key,
                active_players=active_players,
                scene_parameters=scene_parameters,
                topology_per_player=topology_per_player,
                filtered_3d_per_player=filtered_3d_per_player,
                heights_per_player=heights_per_player,
            )
            if n_pairs > 0:
                total_pairs += n_pairs
                affected_frames += 1
                print(
                    f"  [COLLISION] Frame {f_key}: {n_pairs} coppie [{details}] | "
                    f"penetrazione max capsule {pen_before * 100:.1f} cm -> {pen_after * 100:.1f} cm"
                )

        if total_pairs == 0:
            print("  [COLLISION] Nessuna compenetrazione significativa rilevata nella scena.")
        else:
            print(
                f"  [COLLISION] Raffinamento completato: {total_pairs} contatti processati "
                f"su {affected_frames}/{len(sorted_frames)} frame (solo body_pose)."
            )

        return scene_parameters


def resolve_scene_collisions(
    scene_parameters,
    topology_per_player,
    filtered_3d_per_player,
    sorted_frames,
    sorted_players,
    smpl_wrapper,
    config=None,
):
    """Funzione di ingresso rapida da richiamare in `run_pipeline.py` dopo lo smoothing."""
    resolver = CollisionResolver(smpl_wrapper=smpl_wrapper, config=config)
    return resolver.resolve_scene(
        scene_parameters=scene_parameters,
        topology_per_player=topology_per_player,
        filtered_3d_per_player=filtered_3d_per_player,
        sorted_frames=sorted_frames,
        sorted_players=sorted_players,
    )
