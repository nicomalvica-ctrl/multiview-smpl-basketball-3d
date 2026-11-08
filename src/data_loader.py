import json
import cv2
import os

class DataLoaderStaticImages:
    def __init__(self, scene_name, visual_dir):
        """
        Inizializza il DataLoader per una specifica scena in formato COCO.
        """
        self.scene_dir = os.path.join(visual_dir, scene_name, "train")
        self.annotations_path = os.path.join(self.scene_dir, "_annotations.coco.json")
        self.images_dir = self.scene_dir
        
        self.coco_data = None
        self.image_to_annotations = {}
        self._load_annotations()

    def _load_annotations(self):
        if not os.path.exists(self.annotations_path):
            raise FileNotFoundError(f"Errore: File JSON non trovato in {self.annotations_path}")
             
        print(f"Caricamento annotazioni da: {self.annotations_path}")
        with open(self.annotations_path, 'r') as f:
            self.coco_data = json.load(f)
            
        for ann in self.coco_data.get('annotations', []):
            image_id = ann['image_id']
            if image_id not in self.image_to_annotations:
                self.image_to_annotations[image_id] = []
            self.image_to_annotations[image_id].append(ann) 
            
        print(f"Caricate {len(self.coco_data.get('annotations', []))} annotazioni "
              f"distribuite su {len(self.image_to_annotations)} frame unici.")

    def get_frame_data(self, image_id):
        """
        Recupera i keypoints per un frame selezionando, in caso di più soggetti,
        l'annotazione con il maggior numero di keypoints visibili e area maggiore.
        """
        if image_id not in self.image_to_annotations:
            return None
            
        candidates = self.image_to_annotations[image_id]
        if not candidates:
            return None

        best_ann = None
        best_score = -1.0

        for ann in candidates:
            kpts = ann.get('keypoints', [])
            if not kpts:
                continue
            # Conta quanti keypoints sono effettivamente visibili (v == 2)
            vis_count = sum(1 for i in range(2, len(kpts), 3) if kpts[i] == 2)
            bbox = ann.get('bbox', [0, 0, 0, 0])
            area = float(bbox[2] * bbox[3]) if len(bbox) >= 4 else 0.0
            score = vis_count * 1e6 + area
            if score > best_score:
                best_score = score
                best_ann = ann
                
        if best_ann is None or best_score <= 0:
            return None
             
        bbox = best_ann.get('bbox') 
        raw_keypoints = best_ann.get('keypoints') 
        
        filtered_keypoints = []
        if raw_keypoints:
            for i in range(0, len(raw_keypoints), 3):
                x, y, v = raw_keypoints[i], raw_keypoints[i+1], raw_keypoints[i+2]
                if v == 2:
                    filtered_keypoints.append((float(x), float(y), int(v)))
                else:
                    filtered_keypoints.append((None, None, 0))
                     
        return {
            'bbox': bbox,
            'keypoints': filtered_keypoints
        }

    def align_and_extract_static(self, camera_id, load_images=False):
        """
        Allinea ed estrae i metadati e i keypoints per la telecamera richiesta.
        Se load_images=False (default per la pipeline 3D), evita la decodifica
        inutile dei file .jpg da disco velocizzando l'esecuzione di oltre 20x.
        """
        extracted_pairs = []
        prefix = f"out{camera_id}_"
        camera_images = [img for img in self.coco_data.get('images', []) if img['file_name'].startswith(prefix)]
        
        print(f"Trovati {len(camera_images)} frame (images) per la telecamera {camera_id}.")

        for img_info in camera_images:
            image_id = img_info['id']
            file_name = img_info['file_name'] 
            
            frame_data = self.get_frame_data(image_id)
            if not frame_data:
                continue

            frame = None
            if load_images:
                image_path = os.path.join(self.images_dir, file_name)
                if not os.path.exists(image_path):
                    print(f"Attenzione: Immagine fisica non trovata: {file_name}")
                    continue
                frame = cv2.imread(image_path)
                if frame is None:
                    continue

            extracted_pairs.append({
                'file_name': file_name, 
                'image': frame,
                'width': img_info.get('width', 1920),
                'height': img_info.get('height', 1080),
                'bbox': frame_data['bbox'],
                'keypoints': frame_data['keypoints']
            })
                
        print(f"Estrazione completata per telecamera {camera_id}. Create {len(extracted_pairs)} coppie.")
        return extracted_pairs