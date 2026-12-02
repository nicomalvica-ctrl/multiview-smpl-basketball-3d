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


def project_smpl_mesh_on_image(img, vertices_3d, root_3d, faces, cam_node, color=(0, 220, 110), alpha=0.45):
    R, T = cam_node.R, cam_node.T
    rvec, K, D = cam_node.rvec, cam_node.K, cam_node.D
    verts_cam = (R @ vertices_3d.T + T).T
    if np.mean(verts_cam[:, 2]) <= 0.1:
        return img

    pts_2d, _ = cv2.projectPoints(vertices_3d.astype(np.float64), rvec, T, K, D)
    pts_2d = pts_2d.reshape(-1, 2)

    root_2d, _ = cv2.projectPoints(root_3d.reshape(1, 3).astype(np.float64), rvec, T, K, D)
    rx, ry = int(root_2d.flatten()[0]), int(root_2d.flatten()[1])

    face_depths = verts_cam[faces, 2].mean(axis=1)
    order = np.argsort(face_depths)[::-1]

    overlay = img.copy()
    h, w = img.shape[:2]

    polys = pts_2d[faces[order]].astype(np.int32)
    valid_polys = [
        p for p in polys
        if np.all((p[:, 0] >= -100) & (p[:, 0] < w + 100) & (p[:, 1] >= -100) & (p[:, 1] < h + 100))
    ]
    if valid_polys:
        cv2.fillPoly(overlay, valid_polys, color)
        cv2.polylines(overlay, valid_polys[::4], isClosed=True, color=(15, 95, 35), thickness=1, lineType=cv2.LINE_AA)

    blended = cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0)

    if 0 <= rx < w and 0 <= ry < h:
        cv2.circle(blended, (rx, ry), 7, (0, 0, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(blended, (rx, ry), 9, (255, 255, 255), 2, lineType=cv2.LINE_AA)

    return blended


def get_court_lines_3d(player_pos):
    lines = []
    for x in range(-14, 2, 1):
        lines.append((np.array([x, -6.0, 0.0]), np.array([x, 6.0, 0.0]), (65, 65, 65), 1))
    for y in range(-6, 7, 1):
        lines.append((np.array([-14.0, y, 0.0]), np.array([1.0, y, 0.0]), (65, 65, 65), 1))

    lines.append((np.array([0.0, 0.0, 0.0]), np.array([1.2, 0.0, 0.0]), (0, 0, 255), 3))
    lines.append((np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.2, 0.0]), (0, 255, 0), 3))
    lines.append((np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.2]), (255, 120, 0), 3))

    px, py = player_pos[0], player_pos[1]
    x_ft = px - 0.15
    x_base = x_ft - 5.80
    y_left, y_right = py - 2.45, py + 2.45

    lines.append((np.array([x_base, y_left, 0.01]), np.array([x_ft, y_left, 0.01]), (255, 170, 0), 2))
    lines.append((np.array([x_base, y_right, 0.01]), np.array([x_ft, y_right, 0.01]), (255, 170, 0), 2))
    lines.append((np.array([x_base, y_left, 0.01]), np.array([x_base, y_right, 0.01]), (255, 170, 0), 2))
    lines.append((np.array([x_ft, y_left, 0.01]), np.array([x_ft, y_right, 0.01]), (0, 215, 255), 3))

    angles = np.linspace(-np.pi / 2, np.pi / 2, 24)
    for k in range(len(angles) - 1):
        a1, a2 = angles[k], angles[k + 1]
        p1 = np.array([x_ft + 1.80 * np.cos(a1), py + 1.80 * np.sin(a1), 0.01])
        p2 = np.array([x_ft + 1.80 * np.cos(a2), py + 1.80 * np.sin(a2), 0.01])
        lines.append((p1, p2, (0, 215, 255), 2))

    x_backboard = x_base + 1.20
    x_hoop = x_backboard + 0.38
    z_hoop = 3.05
    lines.append((np.array([x_base, py, 0.0]), np.array([x_base, py, 3.30]), (200, 100, 50), 2))
    lines.append((np.array([x_base, py, 3.10]), np.array([x_backboard, py, 3.10]), (200, 100, 50), 2))
    bb_y1, bb_y2 = py - 0.90, py + 0.90
    bb_z1, bb_z2 = 2.90, 3.95
    lines.append((np.array([x_backboard, bb_y1, bb_z1]), np.array([x_backboard, bb_y2, bb_z1]), (240, 240, 240), 2))
    lines.append((np.array([x_backboard, bb_y1, bb_z2]), np.array([x_backboard, bb_y2, bb_z2]), (240, 240, 240), 2))
    lines.append((np.array([x_backboard, bb_y1, bb_z1]), np.array([x_backboard, bb_y1, bb_z2]), (240, 240, 240), 2))
    lines.append((np.array([x_backboard, bb_y2, bb_z1]), np.array([x_backboard, bb_y2, bb_z2]), (240, 240, 240), 2))

    ring_angles = np.linspace(0, 2 * np.pi, 20)
    for k in range(len(ring_angles) - 1):
        ra1, ra2 = ring_angles[k], ring_angles[k + 1]
        rp1 = np.array([x_hoop + 0.225 * np.cos(ra1), py + 0.225 * np.sin(ra1), z_hoop])
        rp2 = np.array([x_hoop + 0.225 * np.cos(ra2), py + 0.225 * np.sin(ra2), z_hoop])
        lines.append((rp1, rp2, (0, 90, 255), 3))

    return lines


def make_virtual_camera(eye, target, up=np.array([0.0, 0.0, 1.0]), w=640, h=560, fov_deg=42.0):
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


def render_shaded_avatar_on_panel(panel, verts, faces, vcam):
    shadow_verts = verts.copy()
    shadow_verts[:, 2] = 0.005
    s2d, val_s, _ = project_3d_pts(shadow_verts, vcam)
    if val_s.all():
        s_polys = s2d[faces[::4]].astype(np.int32)
        cv2.fillPoly(panel, s_polys, (16, 16, 16))

    verts_cam = (vcam['R'] @ verts.T + vcam['tvec']).T
    v2d, val_v, _ = project_3d_pts(verts, vcam)
    if not val_v.all():
        return

    v0 = verts_cam[faces[:, 0]]
    v1 = verts_cam[faces[:, 1]]
    v2 = verts_cam[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8)

    view_dirs = v0 / (np.linalg.norm(v0, axis=1, keepdims=True) + 1e-8)
    dot_view = np.sum(normals * view_dirs, axis=1)
    front_mask = dot_view < -0.02
    vis_faces = faces[front_mask]
    vis_normals = normals[front_mask]
    vis_view_cos = np.clip(-dot_view[front_mask], 0.0, 1.0)

    depths = verts_cam[vis_faces, 2].mean(axis=1)
    order = np.argsort(depths)[::-1]
    vis_faces = vis_faces[order]
    vis_normals = vis_normals[order]
    vis_view_cos = vis_view_cos[order]

    light_dir = np.array([0.25, -0.45, -0.86])
    light_dir = light_dir / np.linalg.norm(light_dir)
    lambert = np.clip(vis_normals @ light_dir, 0.0, 1.0)

    intensity = np.clip(0.15 + 0.50 * lambert + 0.35 * (vis_view_cos ** 1.1), 0.15, 1.0)

    polys = np.round(v2d[vis_faces]).astype(np.int32)
    for poly, inten in zip(polys, intensity):
        col = (int(105 * inten), int(215 * inten), int(95 * inten))
        cv2.fillPoly(panel, [poly], col)

    cv2.polylines(panel, polys[::5], isClosed=True, color=(35, 80, 35), thickness=1, lineType=cv2.LINE_AA)


def render_3d_world_scene_cv2(verts, faces, root_traj, idx, f_key, court_lines, multiview_system):
    canvas = np.full((640, 1280, 3), 24, dtype=np.uint8)
    pelvis = root_traj[idx]
    p0 = root_traj[0]
    ground_p0 = np.array([p0[0], p0[1], 0.0])

    vcam_global = make_virtual_camera(
        eye=np.array([-18.5, -14.5, 9.8]),
        target=np.array([-6.5, -0.5, 0.8]),
        w=640, h=560, fov_deg=55.0
    )

    vcam_zoom = make_virtual_camera(
        eye=ground_p0 + np.array([-2.2, -3.8, 1.25]),
        target=ground_p0 + np.array([-0.05, 0.0, 0.92]),
        w=640, h=560, fov_deg=36.0
    )

    for panel_idx, vcam in enumerate([vcam_global, vcam_zoom]):
        panel = canvas[80:640, panel_idx * 640:(panel_idx + 1) * 640]

        for p1, p2, col, thick in court_lines:
            pts, val, _ = project_3d_pts(np.vstack([p1, p2]), vcam)
            if val.all():
                cv2.line(panel, tuple(pts[0].astype(int)), tuple(pts[1].astype(int)), col, thick, cv2.LINE_AA)

        if panel_idx == 0:
            orig_2d, val_o, _ = project_3d_pts([[0, 0, 0]], vcam)
            if val_o[0]:
                cv2.putText(panel, "World (0,0,0)", tuple(orig_2d[0].astype(int) + [6, -6]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 255), 1, cv2.LINE_AA)
            for cam_id, cam in multiview_system.cameras.items():
                cw = cam.C_world
                c2d, val_c, _ = project_3d_pts([cw, [cw[0], cw[1], 0.0]], vcam)
                if val_c.all():
                    p_top, p_bot = tuple(c2d[0].astype(int)), tuple(c2d[1].astype(int))
                    cv2.line(panel, p_bot, p_top, (0, 130, 230), 1, cv2.LINE_AA)
                    cv2.circle(panel, p_top, 5, (0, 165, 255), -1, cv2.LINE_AA)
                    cv2.putText(panel, cam_id, (p_top[0] + 6, max(18, p_top[1] - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 210, 255), 1, cv2.LINE_AA)

        render_shaded_avatar_on_panel(panel, verts, faces, vcam)

        traj_2d, val_t, _ = project_3d_pts(root_traj[:idx + 1], vcam)
        if val_t.all() and len(traj_2d) > 1:
            cv2.polylines(panel, [traj_2d.astype(np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)
        if val_t[-1]:
            rp = tuple(traj_2d[-1].astype(int))
            cv2.circle(panel, rp, 6, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(panel, rp, 8, (255, 255, 255), 2, cv2.LINE_AA)

    num_cams = len(multiview_system.cameras)
    cv2.rectangle(canvas, (0, 0), (1280, 80), (15, 15, 15), -1)
    cv2.line(canvas, (0, 80), (1280, 80), (90, 90, 90), 1)
    cv2.line(canvas, (640, 0), (640, 640), (110, 110, 110), 2)

    cv2.putText(canvas, f"VISTA CAMPO & {num_cams} TELECAMERE (Frame {f_key})", (20, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Root Pelvis World: X={pelvis[0]:.2f}m, Y={pelvis[1]:.2f}m, Z={pelvis[2]:.3f}m", (20, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (100, 255, 120), 1, cv2.LINE_AA)

    dz_cm = (pelvis[2] - root_traj[0, 2]) * 100.0
    tot_cm = (root_traj[:, 2].max() - root_traj[:, 2].min()) * 100.0
    cv2.putText(canvas, "VISTA 3D AVATAR & MOVIMENTO ROOT JOINT", (660, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Escursione Verticale Root (Delta Z): {dz_cm:+.1f} cm (Range: {tot_cm:.1f} cm)", (660, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 200, 255), 1, cv2.LINE_AA)

    return canvas


def export_court_reference_obj(filepath, multiview_system, player_pos):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    verts, faces = [], []

    def add_strip(p1, p2, width=0.04, height=0.01):
        base = len(verts) + 1
        d = p2 - p1
        length = np.linalg.norm(d)
        if length < 1e-4:
            return
        nx, ny = (
            (-d[1] / length * (width / 2), d[0] / length * (width / 2))
            if np.linalg.norm(d[:2]) > 1e-4 else (width / 2, 0.0)
        )
        for pt in [p1, p2]:
            verts.append((pt[0] - nx, pt[1] - ny, pt[2]))
            verts.append((pt[0] + nx, pt[1] + ny, pt[2]))
            verts.append((pt[0] + nx, pt[1] + ny, pt[2] + height))
            verts.append((pt[0] - nx, pt[1] - ny, pt[2] + height))
        faces.extend([
            (base, base + 1, base + 5), (base, base + 5, base + 4),
            (base + 3, base + 2, base + 6), (base + 3, base + 6, base + 7)
        ])

    for p1, p2, col, _ in get_court_lines_3d(player_pos):
        add_strip(p1, p2, width=0.05 if col != (65, 65, 65) else 0.015, height=0.008)

    for cam_id, cam in multiview_system.cameras.items():
        cw = cam.C_world
        add_strip(np.array([cw[0], cw[1], 0.0]), cw, width=0.08, height=0.08)

    with open(filepath, 'w') as f:
        f.write(f"# Campo da Basket e {len(multiview_system.cameras)} Telecamere in coordinate World\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for fc in faces:
            f.write(f"f {fc[0]} {fc[1]} {fc[2]}\n")


def generate_validation_videos(
    scene_name,
    visual_dir,
    scene_out_dir,
    cameras,
    sorted_frames,
    vertices_seq,
    root_traj,
    faces,
    multiview_system,
    single_view_exports=('out2', 'out8'),
    video_fps=12.0,
):
    """Genera i video di proiezione multi-vista, single-view e ricostruzione 3D World."""
    train_dir = os.path.join(visual_dir, scene_name, 'train')
    all_files = os.listdir(train_dir)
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
    court_lines = get_court_lines_3d(root_traj[0])

    print(f"\n[VIDEO] Generazione video proiezione su {len(cameras)} telecamere e ricostruzione 3D World...")
    for idx, f_key in enumerate(sorted_frames):
        verts = vertices_seq[f_key]
        pelvis = root_traj[idx]
        panels = []

        for cam_id in cameras:
            prefix = f"{cam_id}_frame_{f_key}"
            matched = [fn for fn in all_files if fn.startswith(prefix) and fn.endswith('.jpg')]
            cam_node = multiview_system.get_camera(cam_id)
            if matched and cam_node is not None:
                img = cv2.imread(os.path.join(train_dir, matched[0]))
                img_over = project_smpl_mesh_on_image(img, verts, pelvis, faces, cam_node)
            else:
                img_over = np.zeros((1080, 1920, 3), dtype=np.uint8)

            panel_small = cv2.resize(img_over, (tile_w, tile_h))
            cv2.rectangle(panel_small, (15, 55), (min(tile_w - 10, 680), 95), (15, 15, 15), -1)
            cv2.putText(
                panel_small,
                f"{cam_id} | Frame {f_key} | Root: ({pelvis[0]:.2f}m, {pelvis[1]:.2f}m, {pelvis[2]:.2f}m)",
                (25, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA
            )
            panels.append(panel_small)

            if cam_id in single_writers:
                img_hd = cv2.resize(img_over, (1920, 1080))
                label = f"{cam_id} | Frame {f_key} | World Root Pelvis: ({pelvis[0]:.2f}m, {pelvis[1]:.2f}m, {pelvis[2]:.2f}m)"
                cv2.rectangle(img_hd, (25, 85), (1220, 140), (15, 15, 15), -1)
                cv2.putText(img_hd, label, (40, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
                single_writers[cam_id].write(img_hd)

        w_grid.write(compose_video_grid(panels, grid_cols, grid_rows, tile_w, tile_h))
        w_3d.write(render_3d_world_scene_cv2(verts, faces, root_traj, idx, f_key, court_lines, multiview_system))

    w_grid.release()
    for writer in single_writers.values():
        writer.release()
    w_3d.release()
