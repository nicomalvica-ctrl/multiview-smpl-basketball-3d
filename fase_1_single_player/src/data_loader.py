import json
import os
import numpy as np

# Ordine canonico dei 18 giunti utilizzato da Triangulation e SMPLOptimizer (identico a Fase 2)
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


class DataLoaderStaticImages:
    """
    DataLoader per scene Single-Player in formato COCO (Fase 1).
    Rimappa automaticamente i 18 keypoint sull'ordine canonico CANONICAL_18_JOINTS
    restituendo matrici (18, 3) con NaN sui giunti assenti (allineato alla Fase 2).
    """

    def __init__(self, scene_name, visual_dir):
        self.scene_dir = os.path.join(visual_dir, scene_name, "train")
        self.annotations_path = os.path.join(self.scene_dir, "_annotations.coco.json")

        self.coco_data = None
        self.categories = {}
        self.image_to_annotations = {}
        self._load_annotations()

    def _load_annotations(self):
        if not os.path.exists(self.annotations_path):
            raise FileNotFoundError(f"Errore: File JSON non trovato in {self.annotations_path}")

        print(f"Caricamento annotazioni da: {self.annotations_path}")
        with open(self.annotations_path, 'r') as f:
            self.coco_data = json.load(f)

        # Costruisce la permutazione dinamica dei 18 giunti verso CANONICAL_18_JOINTS
        for cat in self.coco_data.get('categories', []):
            cat_id = cat['id']
            kpt_names = cat.get('keypoints', [])
            if len(kpt_names) == 18:
                remap_idx = [
                    kpt_names.index(joint_name) if joint_name in kpt_names else idx
                    for idx, joint_name in enumerate(CANONICAL_18_JOINTS)
                ]
                self.categories[cat_id] = {
                    'id': cat_id,
                    'name': cat.get('name', f"person_{cat_id}"),
                    'remap_idx': remap_idx
                }

        for ann in self.coco_data.get('annotations', []):
            image_id = ann['image_id']
            cat_id = ann.get('category_id')
            if self.categories and cat_id not in self.categories:
                continue
            self.image_to_annotations.setdefault(image_id, []).append(ann)

        print(f"Caricate {len(self.coco_data.get('annotations', []))} annotazioni "
              f"distribuite su {len(self.image_to_annotations)} frame unici.")

    def _parse_and_remap_keypoints(self, raw_keypoints, remap_idx, include_occluded=True):
        """
        Converte il vettore piatto [x0, y0, v0, ...] in una matrice np.ndarray(18, 3)
        ordinata secondo CANONICAL_18_JOINTS (identico alla Fase 2).
        Filtra v=0 e coordinate nulle [0, 0]; accetta v=1 se include_occluded=True.
        """
        if not raw_keypoints or len(raw_keypoints) < 54:
            return np.full((18, 3), np.nan, dtype=np.float32)

        raw_triplets = [
            (float(raw_keypoints[i]), float(raw_keypoints[i + 1]), int(raw_keypoints[i + 2]))
            for i in range(0, 54, 3)
        ]

        remapped = np.full((18, 3), np.nan, dtype=np.float32)
        min_v = 1 if include_occluded else 2

        for canon_idx, src_idx in enumerate(remap_idx):
            x, y, v = raw_triplets[src_idx]
            if v >= min_v and not (x == 0.0 and y == 0.0):
                remapped[canon_idx] = [x, y, float(v)]
            else:
                remapped[canon_idx] = [np.nan, np.nan, 0.0]

        return remapped

    def get_frame_data(self, image_id, include_occluded=True):
        """
        Recupera i keypoints per un frame selezionando, in caso di più soggetti,
        l'annotazione con il maggior numero di keypoints validi e area maggiore.
        """
        if image_id not in self.image_to_annotations:
            return None

        candidates = self.image_to_annotations[image_id]
        if not candidates:
            return None

        min_v = 1 if include_occluded else 2
        best_ann = None
        best_score = -1.0

        for ann in candidates:
            kpts = ann.get('keypoints', [])
            if not kpts or len(kpts) < 54:
                continue
            vis_v2 = sum(
                1 for i in range(0, 54, 3)
                if kpts[i + 2] == 2 and not (kpts[i] == 0.0 and kpts[i + 1] == 0.0)
            )
            vis_valid = sum(
                1 for i in range(0, 54, 3)
                if kpts[i + 2] >= min_v and not (kpts[i] == 0.0 and kpts[i + 1] == 0.0)
            )
            if vis_valid == 0:
                continue
            bbox = ann.get('bbox', [0, 0, 0, 0])
            area = float(bbox[2] * bbox[3]) if len(bbox) >= 4 else 0.0
            score = vis_v2 * 1e6 + vis_valid * 1e4 + area
            if score > best_score:
                best_score = score
                best_ann = ann

        if best_ann is None:
            return None

        cat_id = best_ann.get('category_id')
        remap_idx = (
            self.categories[cat_id]['remap_idx']
            if cat_id in self.categories else list(range(18))
        )
        filtered_keypoints = self._parse_and_remap_keypoints(
            best_ann.get('keypoints', []),
            remap_idx=remap_idx,
            include_occluded=include_occluded
        )

        return {
            'bbox': best_ann.get('bbox'),
            'keypoints': filtered_keypoints
        }

    def align_and_extract_static(self, camera_id, include_occluded=True):
        """
        Allinea ed estrae i metadati e i keypoints per la telecamera richiesta
        senza decodificare i file .jpg da disco.
        """
        extracted_pairs = []
        prefix = f"out{camera_id}_"
        camera_images = [img for img in self.coco_data.get('images', []) if img['file_name'].startswith(prefix)]

        print(f"Trovati {len(camera_images)} frame (images) per la telecamera {camera_id}.")

        for img_info in camera_images:
            image_id = img_info['id']
            file_name = img_info['file_name']

            frame_data = self.get_frame_data(image_id, include_occluded=include_occluded)
            if not frame_data:
                continue

            extracted_pairs.append({
                'file_name': file_name,
                'width': img_info.get('width', 1920),
                'height': img_info.get('height', 1080),
                'bbox': frame_data['bbox'],
                'keypoints': frame_data['keypoints']
            })

        print(f"Estrazione completata per telecamera {camera_id}. Create {len(extracted_pairs)} coppie.")
        return extracted_pairs

    def load_multiview_frames(self, cameras, include_occluded=True, dtype=np.float32):
        """
        Carica e sincronizza i 18 keypoint 2D su tutte le telecamere richieste,
        restituendo {frame_key: {cam_id: np.ndarray(18, 3)}} con NaN sui giunti assenti.
        """
        frames_data = {}
        for cam_id_str in cameras:
            cam_id_int = int(cam_id_str.replace('out', ''))
            for item in self.align_and_extract_static(camera_id=cam_id_int, include_occluded=include_occluded):
                parts = item['file_name'].split('_')
                if len(parts) < 3:
                    continue
                frame_num = parts[2]
                frames_data.setdefault(frame_num, {})[cam_id_str] = item['keypoints'].astype(dtype, copy=True)
        return frames_data
