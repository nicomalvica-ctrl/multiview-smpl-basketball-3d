import math
import os

import cv2
import numpy as np


def compose_video_grid(panels, cols, rows, tile_w, tile_h):
    total_slots = cols * rows
    padded = list(panels[:total_slots])
    while len(padded) < total_slots:
        padded.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
    grid_rows = [
        np.hstack(padded[r * cols:(r + 1) * cols])
        for r in range(rows)
    ]
    return np.vstack(grid_rows)


def _compute_shaded_front_faces(verts_cam, pts_2d, faces, base_bgr, light_dir, w, h):
    """
    Esegue Back-Face Culling e Lambertian Shading in spazio camera,
    restituendo solo i triangoli frontali visibili con il relativo colore ombreggiato.
    Evita l'effetto XOR (buchi neri) di cv2.fillPoly su poligoni multipli.
    """
    v0 = verts_cam[faces[:, 0]]
    v1 = verts_cam[faces[:, 1]]
    v2 = verts_cam[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8)

    view_dirs = v0 / (np.linalg.norm(v0, axis=1, keepdims=True) + 1e-8)
    dot_view = np.sum(normals * view_dirs, axis=1)
    front_mask = dot_view < 0.02
    if not front_mask.any():
        return [], [], []

    vis_faces = faces[front_mask]
    vis_normals = normals[front_mask]
    vis_view_cos = np.clip(-dot_view[front_mask], 0.0, 1.0)

    polys = np.round(pts_2d[vis_faces]).astype(np.int32)
    in_bounds = (
        (polys[:, :, 0].min(axis=1) >= -80) & (polys[:, :, 0].max(axis=1) < w + 80) &
        (polys[:, :, 1].min(axis=1) >= -80) & (polys[:, :, 1].max(axis=1) < h + 80)
    )
    if not in_bounds.any():
        return [], [], []

    polys = polys[in_bounds]
    vis_faces = vis_faces[in_bounds]
    vis_normals = vis_normals[in_bounds]
    vis_view_cos = vis_view_cos[in_bounds]

    depths = verts_cam[vis_faces, 2].mean(axis=1)
    lambert = np.clip(vis_normals @ light_dir, 0.0, 1.0)
    intensity = np.clip(0.28 + 0.47 * lambert + 0.25 * (vis_view_cos ** 1.1), 0.25, 1.0)

    colors = [
        (int(base_bgr[0] * inten), int(base_bgr[1] * inten), int(base_bgr[2] * inten))
        for inten in intensity
    ]
    return polys, depths, colors


def project_multiplayer_meshes_on_image(img, players_verts_dict, faces, cam_node, alpha=0.55):
    """
    Proietta e disegna con ombreggiatura 3D Lambertiana tutti i giocatori presenti
    nel frame sulla vista della telecamera, ordinando le facce per profondità globale.
    """
    R, T = cam_node.R, cam_node.T
    rvec, K, D = cam_node.rvec, cam_node.K, cam_node.D
    h, w = img.shape[:2]

    overlay = img.copy()
    light_dir = np.array([0.20, -0.45, -0.87], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)

    all_polys = []
    all_depths = []
    all_colors = []
    labels_to_draw = []

    for player_name, verts_3d in players_verts_dict.items():
        verts_cam = (R @ verts_3d.T + T).T
        if np.mean(verts_cam[:, 2]) <= 0.2:
            continue

        pts_2d, _ = cv2.projectPoints(verts_3d.astype(np.float64), rvec, T, K, D)
        pts_2d = pts_2d.reshape(-1, 2)

        base_bgr = (50, 65, 240) if player_name.startswith("Red") else (245, 225, 175)
        polys, depths, colors = _compute_shaded_front_faces(verts_cam, pts_2d, faces, base_bgr, light_dir, w, h)

        for p, d, c in zip(polys, depths, colors):
            all_polys.append(p)
            all_depths.append(d)
            all_colors.append(c)

        head_3d = verts_3d[verts_3d[:, 2].argmax()].reshape(1, 3) + np.array([[0.0, 0.0, 0.18]])
        head_2d, _ = cv2.projectPoints(head_3d.astype(np.float64), rvec, T, K, D)
        hx, hy = int(head_2d.flatten()[0]), int(head_2d.flatten()[1])
        if 0 <= hx < w and 0 <= hy < h:
            labels_to_draw.append((hx, hy, player_name, base_bgr))

    if all_polys:
        order = np.argsort(all_depths)[::-1]
        for idx in order:
            cv2.fillPoly(overlay, [all_polys[idx]], all_colors[idx])

    blended = cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0)

    for hx, hy, p_name, col in labels_to_draw:
        (tw, th), _ = cv2.getTextSize(p_name, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(blended, (hx - tw // 2 - 6, hy - th - 10), (hx + tw // 2 + 6, hy + 4), (15, 15, 15), -1)
        cv2.putText(blended, p_name, (hx - tw // 2, hy - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)

    return blended


def get_full_court_lines_3d():
    lines = []
    for x in range(-14, 15, 2):
        lines.append((np.array([float(x), -7.5, 0.0]), np.array([float(x), 7.5, 0.0]), (52, 52, 52), 1))
    for y in range(-7, 8, 2):
        lines.append((np.array([-14.0, float(y), 0.0]), np.array([14.0, float(y), 0.0]), (52, 52, 52), 1))

    lines.append((np.array([-14.0, -7.5, 0.01]), np.array([14.0, -7.5, 0.01]), (220, 220, 220), 2))
    lines.append((np.array([-14.0, 7.5, 0.01]), np.array([14.0, 7.5, 0.01]), (220, 220, 220), 2))
    lines.append((np.array([-14.0, -7.5, 0.01]), np.array([-14.0, 7.5, 0.01]), (220, 220, 220), 2))
    lines.append((np.array([14.0, -7.5, 0.01]), np.array([14.0, 7.5, 0.01]), (220, 220, 220), 2))
    lines.append((np.array([0.0, -7.5, 0.01]), np.array([0.0, 7.5, 0.01]), (200, 200, 200), 2))

    c_angles = np.linspace(0, 2 * np.pi, 32)
    for k in range(len(c_angles) - 1):
        p1 = np.array([1.80 * np.cos(c_angles[k]), 1.80 * np.sin(c_angles[k]), 0.01])
        p2 = np.array([1.80 * np.cos(c_angles[k + 1]), 1.80 * np.sin(c_angles[k + 1]), 0.01])
        lines.append((p1, p2, (200, 200, 200), 1))

    lines.append((np.array([0.0, 0.0, 0.0]), np.array([1.5, 0.0, 0.0]), (0, 0, 255), 3))
    lines.append((np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.5, 0.0]), (0, 255, 0), 3))
    lines.append((np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.5]), (255, 120, 0), 3))

    for sign in [-1.0, 1.0]:
        x_base = sign * 14.0
        x_ft = sign * (14.0 - 5.80)
        lines.append((np.array([x_base, -2.45, 0.01]), np.array([x_ft, -2.45, 0.01]), (255, 170, 0), 2))
        lines.append((np.array([x_base, 2.45, 0.01]), np.array([x_ft, 2.45, 0.01]), (255, 170, 0), 2))
        lines.append((np.array([x_ft, -2.45, 0.01]), np.array([x_ft, 2.45, 0.01]), (0, 215, 255), 2))

        x_bb = sign * (14.0 - 1.20)
        x_hoop = x_bb - sign * 0.38
        lines.append((np.array([x_base, 0.0, 0.0]), np.array([x_base, 0.0, 3.30]), (180, 100, 50), 2))
        lines.append((np.array([x_base, 0.0, 3.10]), np.array([x_bb, 0.0, 3.10]), (180, 100, 50), 2))
        lines.append((np.array([x_bb, -0.90, 2.90]), np.array([x_bb, 0.90, 2.90]), (240, 240, 240), 2))
        lines.append((np.array([x_bb, -0.90, 3.95]), np.array([x_bb, 0.90, 3.95]), (240, 240, 240), 2))
        lines.append((np.array([x_bb, -0.90, 2.90]), np.array([x_bb, -0.90, 3.95]), (240, 240, 240), 2))
        lines.append((np.array([x_bb, 0.90, 2.90]), np.array([x_bb, 0.90, 3.95]), (240, 240, 240), 2))

        ring_angles = np.linspace(0, 2 * np.pi, 18)
        for k in range(len(ring_angles) - 1):
            rp1 = np.array([x_hoop + 0.225 * np.cos(ring_angles[k]), 0.225 * np.sin(ring_angles[k]), 3.05])
            rp2 = np.array([x_hoop + 0.225 * np.cos(ring_angles[k + 1]), 0.225 * np.sin(ring_angles[k + 1]), 3.05])
            lines.append((rp1, rp2, (0, 90, 255), 3))

    return lines


def make_virtual_camera(eye, target, up=np.array([0.0, 0.0, 1.0]), w=640, h=560, fov_deg=48.0):
    z_axis = target - eye
    z_axis = z_axis / (np.linalg.norm(z_axis) + 1e-8)
    x_axis = np.cross(z_axis, up)
    x_axis = x_axis / (np.linalg.norm(x_axis) + 1e-8)
    y_axis = np.cross(z_axis, x_axis)

    R = np.vstack([x_axis, y_axis, z_axis])
    tvec = -R @ eye.reshape(3, 1)
    rvec, _ = cv2.Rodrigues(R)
    f = (w / 2.0) / np.tan(np.deg2rad(fov_deg / 2.0))
    K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]], dtype=np.float64)
    return {'R': R, 'tvec': tvec, 'rvec': rvec, 'K': K, 'D': np.zeros(5), 'w': w, 'h': h}


def project_3d_pts(pts_3d, vcam):
    pts_3d = np.atleast_2d(pts_3d).astype(np.float64)
    pts_cam = (vcam['R'] @ pts_3d.T + vcam['tvec']).T
    valid = pts_cam[:, 2] > 0.1
    pts_2d, _ = cv2.projectPoints(pts_3d, vcam['rvec'], vcam['tvec'], vcam['K'], vcam['D'])
    return pts_2d.reshape(-1, 2), valid, pts_cam[:, 2]


def render_multiplayer_world_cv2(players_verts_dict, faces, f_key, court_lines, multiview_system, total_players):
    """
    Renderizza la vista 3D globale dell'arena (con telecamere e intero campo)
    e la vista tattica ravvicinata dei giocatori con shading 3D solido (senza buchi XOR).
    """
    canvas = np.full((640, 1280, 3), 24, dtype=np.uint8)

    all_roots = [v.mean(axis=0) for v in players_verts_dict.values()]
    center_action = np.mean(all_roots, axis=0) if all_roots else np.array([7.5, 0.0, 1.0])

    vcam_global = make_virtual_camera(
        eye=np.array([-6.0, -34.0, 22.0]),
        target=np.array([1.5, 0.0, 1.0]),
        w=640, h=560, fov_deg=56.0
    )

    vcam_action = make_virtual_camera(
        eye=np.array([center_action[0] - 11.5, center_action[1] - 11.0, 6.2]),
        target=np.array([center_action[0] + 0.5, center_action[1], 0.90]),
        w=640, h=560, fov_deg=40.0
    )

    light_dir = np.array([0.25, -0.45, -0.86], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)

    for panel_idx, vcam in enumerate([vcam_global, vcam_action]):
        panel = canvas[80:640, panel_idx * 640:(panel_idx + 1) * 640]

        for p1, p2, col, thick in court_lines:
            pts, val, _ = project_3d_pts(np.vstack([p1, p2]), vcam)
            if val.all():
                cv2.line(panel, tuple(pts[0].astype(int)), tuple(pts[1].astype(int)), col, thick, cv2.LINE_AA)

        if panel_idx == 0:
            for cam_id, cam in multiview_system.cameras.items():
                cw = cam.C_world
                c2d, val_c, _ = project_3d_pts([cw, [cw[0], cw[1], 0.0]], vcam)
                if val_c.all():
                    p_top, p_bot = tuple(c2d[0].astype(int)), tuple(c2d[1].astype(int))
                    cv2.line(panel, p_bot, p_top, (0, 140, 240), 1, cv2.LINE_AA)
                    cv2.circle(panel, p_top, 5, (0, 180, 255), -1, cv2.LINE_AA)
                    cv2.putText(panel, cam_id, (p_top[0] + 6, max(16, p_top[1] - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 220, 255), 1, cv2.LINE_AA)

        for verts in players_verts_dict.values():
            shadow_v = verts.copy()
            shadow_v[:, 2] = 0.01
            s2d, val_s, _ = project_3d_pts(shadow_v, vcam)
            if val_s.all():
                for sp in s2d[faces[::6]].astype(np.int32):
                    cv2.fillPoly(panel, [sp], (14, 14, 14))

        panel_polys, panel_depths, panel_colors = [], [], []
        panel_labels = []

        for p_name, verts in players_verts_dict.items():
            verts_cam = (vcam['R'] @ verts.T + vcam['tvec']).T
            v2d, val_v, _ = project_3d_pts(verts, vcam)
            if not val_v.all():
                continue

            base_bgr = (50, 65, 240) if p_name.startswith("Red") else (245, 225, 175)
            polys, depths, colors = _compute_shaded_front_faces(
                verts_cam, v2d, faces, base_bgr, light_dir, vcam['w'], vcam['h']
            )
            for p, d, c in zip(polys, depths, colors):
                panel_polys.append(p)
                panel_depths.append(d)
                panel_colors.append(c)

            head_pt = verts[verts[:, 2].argmax()] + np.array([0.0, 0.0, 0.22])
            h2d, val_h, _ = project_3d_pts([head_pt], vcam)
            if val_h[0]:
                hx, hy = int(h2d[0, 0]), int(h2d[0, 1])
                if 0 <= hx < vcam['w'] and 0 <= hy < vcam['h']:
                    panel_labels.append((hx, hy, p_name, base_bgr))

        if panel_polys:
            order = np.argsort(panel_depths)[::-1]
            for idx in order:
                cv2.fillPoly(panel, [panel_polys[idx]], panel_colors[idx])

        for hx, hy, p_name, col in panel_labels:
            (tw, th), _ = cv2.getTextSize(p_name, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            cv2.rectangle(panel, (hx - tw // 2 - 3, hy - th - 6), (hx + tw // 2 + 3, hy + 2), (18, 18, 18), -1)
            cv2.putText(panel, p_name, (hx - tw // 2, hy - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)

    num_cams = len(multiview_system.cameras)
    cv2.rectangle(canvas, (0, 0), (1280, 80), (15, 15, 15), -1)
    cv2.line(canvas, (0, 80), (1280, 80), (90, 90, 90), 1)
    cv2.line(canvas, (640, 0), (640, 640), (110, 110, 110), 2)

    cv2.putText(canvas, f"VISTA CAMPO & {num_cams} TELECAMERE (Frame {f_key})", (20, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Giocatori 3D attivi nel World: {len(players_verts_dict)}/{total_players} | {num_cams} Telecamere calibrate", (20, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 255, 120), 1, cv2.LINE_AA)

    cv2.putText(canvas, "VISTA TATTICA 3D MULTI-GIOCATORE (Red vs White)", (660, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Shading Lambertiano 3D Solido & Coordinate World (.OBJ / .MTL)", (660, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 200, 255), 1, cv2.LINE_AA)

    return canvas


def write_mtl_file(mtl_filepath):
    os.makedirs(os.path.dirname(mtl_filepath), exist_ok=True)
    mtl_content = (
        "# Materiali Scena Multi-Giocatore Sanbapolis\n"
        "newmtl Team_Red\n"
        "Ka 0.25 0.04 0.04\n"
        "Kd 0.88 0.16 0.14\n"
        "Ks 0.20 0.20 0.20\n"
        "Ns 35.0\n"
        "d 1.0\n\n"
        "newmtl Team_White\n"
        "Ka 0.22 0.25 0.28\n"
        "Kd 0.88 0.92 0.96\n"
        "Ks 0.25 0.25 0.25\n"
        "Ns 40.0\n"
        "d 1.0\n\n"
        "newmtl Court_Lines\n"
        "Ka 0.20 0.20 0.20\n"
        "Kd 0.95 0.75 0.10\n"
        "Ks 0.10 0.10 0.10\n"
        "d 1.0\n\n"
        "newmtl Camera_Rig\n"
        "Ka 0.05 0.20 0.30\n"
        "Kd 0.10 0.75 0.95\n"
        "d 1.0\n"
    )
    with open(mtl_filepath, 'w') as f:
        f.write(mtl_content)


def export_full_court_and_cameras_obj(filepath, multiview_system, mtl_filename="world_materials.mtl"):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    verts, faces_court, faces_cams = [], [], []

    def add_strip(p1, p2, target_faces, width=0.05, height=0.01):
        base = len(verts) + 1
        d = p2 - p1
        length = np.linalg.norm(d)
        if length < 1e-4:
            return
        if np.linalg.norm(d[:2]) > 1e-4:
            nx, ny = -d[1] / length * (width / 2.0), d[0] / length * (width / 2.0)
        else:
            nx, ny = width / 2.0, 0.0
        for pt in [p1, p2]:
            verts.append((pt[0] - nx, pt[1] - ny, pt[2]))
            verts.append((pt[0] + nx, pt[1] + ny, pt[2]))
            verts.append((pt[0] + nx, pt[1] + ny, pt[2] + height))
            verts.append((pt[0] - nx, pt[1] - ny, pt[2] + height))
        target_faces.extend([
            (base, base + 1, base + 5), (base, base + 5, base + 4),
            (base + 3, base + 2, base + 6), (base + 3, base + 6, base + 7)
        ])

    corners = [
        np.array([-14.0, -7.5, 0.0]), np.array([14.0, -7.5, 0.0]),
        np.array([14.0, 7.5, 0.0]), np.array([-14.0, 7.5, 0.0])
    ]
    for i in range(4):
        add_strip(corners[i], corners[(i + 1) % 4], faces_court, width=0.06)

    add_strip(np.array([0.0, -7.5, 0.0]), np.array([0.0, 7.5, 0.0]), faces_court, width=0.05)
    c_angles = np.linspace(0, 2 * np.pi, 36)
    for k in range(len(c_angles) - 1):
        p1 = np.array([1.80 * np.cos(c_angles[k]), 1.80 * np.sin(c_angles[k]), 0.0])
        p2 = np.array([1.80 * np.cos(c_angles[k + 1]), 1.80 * np.sin(c_angles[k + 1]), 0.0])
        add_strip(p1, p2, faces_court, width=0.04)

    for sign in [-1.0, 1.0]:
        x_base = sign * 14.0
        x_ft = sign * (14.0 - 5.80)
        add_strip(np.array([x_base, -2.45, 0.0]), np.array([x_ft, -2.45, 0.0]), faces_court, width=0.05)
        add_strip(np.array([x_base, 2.45, 0.0]), np.array([x_ft, 2.45, 0.0]), faces_court, width=0.05)
        add_strip(np.array([x_ft, -2.45, 0.0]), np.array([x_ft, 2.45, 0.0]), faces_court, width=0.05)

        x_bb = sign * (14.0 - 1.20)
        x_hoop = x_bb - sign * 0.38
        add_strip(np.array([x_base, 0.0, 0.0]), np.array([x_base, 0.0, 3.30]), faces_court, width=0.08, height=0.08)
        add_strip(np.array([x_base, 0.0, 3.10]), np.array([x_bb, 0.0, 3.10]), faces_court, width=0.06, height=0.06)
        for z_bb in [2.90, 3.95]:
            add_strip(np.array([x_bb, -0.90, z_bb]), np.array([x_bb, 0.90, z_bb]), faces_court, width=0.03, height=0.03)
        for y_bb in [-0.90, 0.90]:
            add_strip(np.array([x_bb, y_bb, 2.90]), np.array([x_bb, y_bb, 3.95]), faces_court, width=0.03, height=0.03)

        r_angles = np.linspace(0, 2 * np.pi, 20)
        for k in range(len(r_angles) - 1):
            rp1 = np.array([x_hoop + 0.225 * np.cos(r_angles[k]), 0.225 * np.sin(r_angles[k]), 3.05])
            rp2 = np.array([x_hoop + 0.225 * np.cos(r_angles[k + 1]), 0.225 * np.sin(r_angles[k + 1]), 3.05])
            add_strip(rp1, rp2, faces_court, width=0.03, height=0.03)

    for cam in multiview_system.cameras.values():
        cw = cam.C_world
        add_strip(np.array([cw[0], cw[1], 0.0]), cw, faces_cams, width=0.10, height=0.10)
        look_dir = cam.R.T @ np.array([0.0, 0.0, 1.5])
        add_strip(cw, cw + look_dir, faces_cams, width=0.06, height=0.06)

    with open(filepath, 'w') as f:
        f.write(f"# Campo da Basket Regolamentare e {len(multiview_system.cameras)} Telecamere in coordinate World\n")
        f.write(f"mtllib {mtl_filename}\n\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        f.write("\no Basketball_Court_World\ng Basketball_Court_World\nusemtl Court_Lines\n")
        for fc in faces_court:
            f.write(f"f {fc[0]} {fc[1]} {fc[2]}\n")
        f.write("\no Cameras_Rig_World\ng Cameras_Rig_World\nusemtl Camera_Rig\n")
        for fc in faces_cams:
            f.write(f"f {fc[0]} {fc[1]} {fc[2]}\n")


def generate_validation_videos(
    scene_name,
    visual_dir,
    scene_out_dir,
    cameras,
    sorted_frames,
    sorted_players,
    image_files,
    vertices_by_frame,
    faces,
    multiview_system,
    single_view_exports=('out1',),
    video_fps=5.0,
):
    """Genera i video di proiezione multi-vista, single-view e ricostruzione 3D World."""
    train_dir = os.path.join(visual_dir, scene_name, 'train')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    grid_cols = max(1, math.ceil(len(cameras) / 2))
    grid_rows = 2 if len(cameras) > 1 else 1
    tile_w = 1920 // grid_cols
    tile_h = 1080 // grid_rows

    grid_video_path = os.path.join(scene_out_dir, f'smpl_projection_{len(cameras)}cams.mp4')
    court_video_path = os.path.join(scene_out_dir, 'smpl_3d_world_court.mp4')

    w_grid = cv2.VideoWriter(grid_video_path, fourcc, video_fps, (tile_w * grid_cols, tile_h * grid_rows))
    single_writers = {
        cam_id: cv2.VideoWriter(os.path.join(scene_out_dir, f'smpl_projection_{cam_id}.mp4'), fourcc, video_fps, (1920, 1080))
        for cam_id in single_view_exports if cam_id in cameras
    }
    w_3d = cv2.VideoWriter(court_video_path, fourcc, video_fps, (1280, 640))

    court_lines = get_full_court_lines_3d()
    total_players = len(sorted_players)

    print(f"\n[VIDEO] Generazione video proiezione su {len(cameras)} telecamere e ricostruzione 3D World...")
    for f_key in sorted_frames:
        p_verts = vertices_by_frame[f_key]
        panels = []

        for cam_id in cameras:
            fname = image_files.get(f_key, {}).get(cam_id)
            img_path = os.path.join(train_dir, fname) if fname else None
            cam_node = multiview_system.get_camera(cam_id)
            if img_path and os.path.exists(img_path) and cam_node is not None:
                img = cv2.imread(img_path)
                img_over = project_multiplayer_meshes_on_image(img, p_verts, faces, cam_node)
            else:
                img_over = np.zeros((2160, 3840, 3), dtype=np.uint8)

            if cam_id in single_writers:
                img_hd = cv2.resize(img_over, (1920, 1080))
                cv2.rectangle(img_hd, (20, 20), (780, 65), (15, 15, 15), -1)
                cv2.putText(img_hd, f"{cam_id} | Frame {f_key} | Active 3D Players: {len(p_verts)}",
                            (32, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (255, 255, 255), 2, cv2.LINE_AA)
                single_writers[cam_id].write(img_hd)

            tile = cv2.resize(img_over, (tile_w, tile_h))
            cv2.rectangle(tile, (10, 10), (min(tile_w - 10, 360), 44), (15, 15, 15), -1)
            cv2.putText(tile, f"{cam_id} | Frame {f_key}", (18, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
            panels.append(tile)

        w_grid.write(compose_video_grid(panels, grid_cols, grid_rows, tile_w, tile_h))
        w_3d.write(render_multiplayer_world_cv2(p_verts, faces, f_key, court_lines, multiview_system, total_players))

    w_grid.release()
    for writer in single_writers.values():
        writer.release()
    w_3d.release()
