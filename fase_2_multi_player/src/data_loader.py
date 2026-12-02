import json
import os
import numpy as np

# Ordine canonico dei 18 giunti utilizzato da Triangulation e SMPLOptimizer
CANONICAL_18_JOINTS = [
    'Hips',       #  0
    'RHip',       #  1
    'RKnee',      #  2
    'RAnkle',     #  3
    'RFoot',      #  4
    'LHip',       #  5
    'LKnee',      #  6
    'LAnkle',     #  7
    'LFoot',      #  8
    'Spine',      #  9
    'Neck',       # 10
    'Head',       # 11
    'RShoulder',  # 12
    'RElbow',     # 13
    'RHand',      # 14
    'LShoulder',  # 15
    'LElbow',     # 16
    'LHand'       # 17
]


class DataLoaderMultiPlayer:
    """
    DataLoader per scene Multi-Giocatore (es. hpe_01).
    Estrae tutti i giocatori identificati da category_id (es. Red_11, White_10)
    e rimappa automaticamente l'ordine dei 18 keypoint COCO nell'ordine canonico.
    """
    def __init__(self, scene_name, visual_dir):
        self.scene_dir = os.path.join(visual_dir, scene_name, "train")
        self.annotations_path = os.path.join(self.scene_dir, "_annotations.coco.json")

        self.coco_data = None
        self.categories = {}          # cat_id -> {'name': 'Red_11', 'remap_idx': [...]}
        self.image_to_annotations = {}
        self._load_annotations()

    def _load_annotations(self):
        if not os.path.exists(self.annotations_path):
            raise FileNotFoundError(f"Errore: File JSON non trovato in {self.annotations_path}")

        print(f"Caricamento annotazioni Multi-Player da: {self.annotations_path}")
        with open(self.annotations_path, 'r') as f:
            self.coco_data = json.load(f)

        # Costruisce la mappa delle categorie giocatori e la permutazione dei 18 giunti
        for cat in self.coco_data.get('categories', []):
            cat_id = cat['id']
            cat_name = cat.get('name', f"Player_{cat_id}")
            kpt_names = cat.get('keypoints', [])
            if len(kpt_names) == 18:
                remap_idx = [
                    kpt_names.index(joint_name) if joint_name in kpt_names else idx
                    for idx, joint_name in enumerate(CANONICAL_18_JOINTS)
                ]
                self.categories[cat_id] = {
                    'id': cat_id,
                    'name': cat_name,
                    'remap_idx': remap_idx
                }

        for ann in self.coco_data.get('annotations', []):
            image_id = ann['image_id']
            cat_id = ann.get('category_id')
            if cat_id not in self.categories:
                continue
            self.image_to_annotations.setdefault(image_id, []).append(ann)

        player_names = [c['name'] for c in self.categories.values()]
        print(f"  [OK] Rilevati {len(self.categories)} giocatori a roster: {', '.join(player_names)}")
        print(f"  [OK] Caricate {len(self.coco_data.get('annotations', []))} annotazioni su "
              f"{len(self.image_to_annotations)} immagini.")

    def _parse_and_remap_keypoints(self, raw_keypoints, remap_idx, include_occluded=True):
        """
        Converte il vettore piatto [x0,y0,v0, ...] in una matrice (18, 3) ordinata secondo
        CANONICAL_18_JOINTS. Accetta sia v=2 (visibile) sia v=1 (parzialmente occluso).
        """
        if not raw_keypoints or len(raw_keypoints) < 54:
            return np.full((18, 3), np.nan, dtype=np.float32)

        raw_triplets = []
        for i in range(0, 54, 3):
            x, y, v = float(raw_keypoints[i]), float(raw_keypoints[i + 1]), int(raw_keypoints[i + 2])
            raw_triplets.append((x, y, v))

        remapped = np.full((18, 3), np.nan, dtype=np.float32)
        min_v = 1 if include_occluded else 2

        for canon_idx, src_idx in enumerate(remap_idx):
            x, y, v = raw_triplets[src_idx]
            # Filtra i punti non annotati (v=0) o con coordinate nulle [0, 0]
            if v >= min_v and not (x == 0.0 and y == 0.0):
                remapped[canon_idx] = [x, y, float(v)]
            else:
                remapped[canon_idx] = [np.nan, np.nan, 0.0]

        return remapped

    def extract_multiplayer_scene_data(self, camera_folders, include_occluded=True):
        """
        Organizza l'intera scena in una struttura gerarchica:
        frames_data[frame_key][player_name][cam_id] = np.ndarray(18, 3)
        bboxes_data[frame_key][player_name][cam_id] = [x, y, w, h]
        image_files[frame_key][cam_id] = file_name
        """
        frames_data = {}
        bboxes_data = {}
        image_files = {}
        active_players_set = set()

        cam_set = set(camera_folders)

        for img_info in self.coco_data.get('images', []):
            img_id = img_info['id']
            file_name = img_info['file_name']
            parts = file_name.split('_')
            if len(parts) < 3:
                continue

            cam_id = parts[0]      # es. 'out1'
            frame_key = parts[2]   # es. '0001'
            if cam_id not in cam_set:
                continue

            image_files.setdefault(frame_key, {})[cam_id] = file_name
            anns = self.image_to_annotations.get(img_id, [])

            # Se per errore ci sono due annotazioni dello stesso giocatore nella stessa immagine,
            # tiene quella con più keypoint visibili
            best_ann_per_player = {}
            for ann in anns:
                cat_id = ann['category_id']
                player_name = self.categories[cat_id]['name']
                kpts = ann.get('keypoints', [])
                vis_score = sum(1 for i in range(2, len(kpts), 3) if kpts[i] >= 1)
                if player_name not in best_ann_per_player or vis_score > best_ann_per_player[player_name][0]:
                    best_ann_per_player[player_name] = (vis_score, ann)

            for player_name, (_, ann) in best_ann_per_player.items():
                cat_info = self.categories[ann['category_id']]
                kpts_18 = self._parse_and_remap_keypoints(
                    ann.get('keypoints', []),
                    cat_info['remap_idx'],
                    include_occluded=include_occluded
                )
                if not np.isnan(kpts_18[:, :2]).all():
                    frames_data.setdefault(frame_key, {}).setdefault(player_name, {})[cam_id] = kpts_18
                    bboxes_data.setdefault(frame_key, {}).setdefault(player_name, {})[cam_id] = ann.get('bbox', [0, 0, 0, 0])
                    active_players_set.add(player_name)

        sorted_frames = sorted(frames_data.keys())
        sorted_players = sorted(active_players_set)
        print(f"  [OK] Sincronizzazione completata: {len(sorted_frames)} frame temporali, "
              f"{len(sorted_players)} giocatori attivi ({', '.join(sorted_players)}).\n")

        return {
            'frames_data': frames_data,
            'bboxes_data': bboxes_data,
            'image_files': image_files,
            'sorted_frames': sorted_frames,
            'sorted_players': sorted_players
        }
        