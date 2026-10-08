import json
import cv2
import os
import numpy as np

class DataLoader:
    def __init__(self, annotations_path, video_dir):
        """
        Inizializza il DataLoader.
        
        Args:
            annotations_path (str): Percorso al file _annotations.coco.json
            video_dir (str): Percorso alla cartella contenente i video (es. hpe_1)
        """
        self.annotations_path = annotations_path
        self.video_dir = video_dir
        self.coco_data = None
        self.image_to_annotations = {}
        
        # 1. Parsing del JSON
        self._load_annotations()

    def _load_annotations(self):
        """Legge il file COCO JSON e mappa le annotazioni all'ID dell'immagine."""
        print(f"Caricamento annotazioni da: {self.annotations_path}")
        with open(self.annotations_path, 'r') as f:
            self.coco_data = json.load(f)
            
        # Creiamo un dizionario veloce: {image_id: [lista_annotazioni]}
        # Per il nostro caso "baseline", ci aspettiamo al massimo 1 annotazione per frame.
        for ann in self.coco_data['annotations']:
            image_id = ann['image_id']
            if image_id not in self.image_to_annotations:
                self.image_to_annotations[image_id] = []
            self.image_to_annotations[image_id].append(ann)
            
        print(f"Caricate {len(self.coco_data['annotations'])} annotazioni "
              f"distribuite su {len(self.image_to_annotations)} frame unici.")

    def get_frame_data(self, image_id):
        """
        Recupera le info per un frame specifico, filtrando i keypoints per confidenza.
        
        Args:
            image_id (int): L'ID dell'immagine nel JSON COCO.
        Returns:
            dict: Dati filtrati (bbox, keypoints) o None se non ci sono annotazioni.
        """
        if image_id not in self.image_to_annotations:
            return None
            
        # Prendiamo la prima annotazione (nel dataset single-player ce n'è solo una)
        ann = self.image_to_annotations[image_id][0]
        
        # category_id = 1 di solito corrisponde a "person" nel formato COCO
        if ann.get('category_id') != 1: 
             return None
             
        bbox = ann.get('bbox') # Formato: [x_min, y_min, width, height]
        raw_keypoints = ann.get('keypoints') # Formato: [x1, y1, v1, x2, y2, v2, ...]
        
        # 2. Gestione Confidence: Estraiamo solo coordinate e filtriamo in base a 'v'
        filtered_keypoints = []
        if raw_keypoints:
             # COCO format raggruppa i keypoints a 3 a 3: x, y, visibility
             for i in range(0, len(raw_keypoints), 3):
                 x = raw_keypoints[i]
                 y = raw_keypoints[i+1]
                 v = raw_keypoints[i+2]
                 
                 # v=0 (non etichettato), v=1 (etichettato ma non visibile), v=2 (etichettato e visibile)
                 # Usiamo una soglia 'v > 0' (o v == 2 per essere più stringenti)
                 if v > 0: 
                     filtered_keypoints.append((x, y, v))
                 else:
                     # Se è occluso/invisibile, salviamo None (o NaN) per ignorarlo nei calcoli successivi
                     filtered_keypoints.append((None, None, 0))
                     
        return {
            'bbox': bbox,
            'keypoints': filtered_keypoints
        }

    def align_and_extract(self, camera_id):
        """
        3. Allineamento Frame (Cruciale).
        Sincronizza il video a 25fps con le annotazioni a 5fps.
        
        Args:
            camera_id (int): ID della telecamera (es. 1 per hpe_1)
        """
        # Trova il video associato a questa telecamera (es. data/visual/hpe_1/out1.mp4)
        video_path = os.path.join(self.video_dir, f"hpe_{camera_id}", f"out{camera_id}.mp4")
        if not os.path.exists(video_path):
            print(f"Errore: Video non trovato in {video_path}")
            return

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
             print(f"Errore: Impossibile aprire il video {video_path}")
             return

        original_fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"Video {video_path} aperto. FPS originali: {original_fps}")
        
        # Sappiamo che le annotazioni sono a 5 fps, il video a 25 fps.
        # Dobbiamo estrarre 1 frame ogni 5.
        frame_skip = 5 
        current_video_frame = 0
        extracted_pairs = [] # Lista di tuple: (Frame_Immagine, Annotazioni)

        # Cerchiamo le immagini associate a questa telecamera nel JSON
        # Assumiamo che i nomi file nel JSON contengano l'ID della camera (es. 'out1_frame_0001.jpg')
        camera_images = [img for img in self.coco_data['images'] if f"out{camera_id}" in img['file_name']]
        
        print(f"Trovate {len(camera_images)} annotazioni associate alla telecamera {camera_id}.")

        for img_info in camera_images:
            image_id = img_info['id']
            frame_data = self.get_frame_data(image_id)
            
            if not frame_data:
                continue

            # Spostiamo il puntatore del video al frame corretto (0, 5, 10...)
            # cv2.CAP_PROP_POS_FRAMES imposta il prossimo frame da leggere
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_video_frame)
            ret, frame = cap.read()
            
            if ret:
                # Abbiamo accoppiato con successo il frame video 4K e le sue annotazioni!
                extracted_pairs.append({
                    'image': frame,
                    'bbox': frame_data['bbox'],
                    'keypoints': frame_data['keypoints']
                })
                # print(f"Estratto frame video {current_video_frame} e accoppiato all'immagine_id {image_id}")
            else:
                print(f"Attenzione: Fine del video raggiunta inaspettatamente al frame {current_video_frame}")
                break
                
            # Avanziamo di 5 frame per il prossimo ciclo
            current_video_frame += frame_skip
            
        cap.release()
        print(f"Estrazione completata per telecamera {camera_id}. Create {len(extracted_pairs)} coppie [Immagine <-> Annotazione].")
        return extracted_pairs

"""
# --- BLOCCO DI TEST ---
# Esegui questo script direttamente per testarlo
if __name__ == "__main__":
    # Aggiorna questi percorsi in base alla struttura del tuo server
    JSON_PATH = "../data/visual/annotations/_annotations.coco.json" # O dove hai messo il JSON
    VIDEO_DIR = "../data/visual/" 
    
    # 1. Inizializziamo il loader
    loader = DataLoader(JSON_PATH, VIDEO_DIR)
    
    # 2 & 3. Testiamo l'estrazione per la telecamera 1
    # Questo caricherà in RAM le coppie [Immagine 4K, Keypoints]
    print("\nInizio allineamento e test estrazione...")
    data_cam1 = loader.align_and_extract(camera_id=1)
    
    if data_cam1 and len(data_cam1) > 0:
        # Stampiamo le info del primo frame estratto per verifica
        first_frame = data_cam1[0]
        print("\n--- RISULTATO PRIMO FRAME ESTRATTO ---")
        print(f"Dimensioni Immagine 4K in RAM: {first_frame['image'].shape}")
        print(f"Bounding Box: {first_frame['bbox']}")
        print(f"Numero Keypoints trovati: {len(first_frame['keypoints'])}")
        print("Primi 3 Keypoints (x, y, visibility):")
        for i, kp in enumerate(first_frame['keypoints'][:3]):
            print(f"  Kp {i+1}: {kp}")
"""


if __name__ == "__main__":
    # Aggiorna questi percorsi in base alla struttura del tuo server
    JSON_PATH = "../data/visual/annotations/_annotations.coco.json"
    VIDEO_DIR = "../data/visual/"
    
    loader = DataLoader(JSON_PATH, VIDEO_DIR)
    
    # Lista esplicita delle telecamere utilizzate nel progetto
    cameras = [1, 2, 3, 4, 5, 7]
    
    for cam_id in cameras:
        print(f"\n--- Test estrazione Telecamera {cam_id} ---")
        data_cam = loader.align_and_extract(camera_id=cam_id)
        
        if data_cam and len(data_cam) > 0:
            print(f"Telecamera {cam_id}: OK ({len(data_cam)} coppie caricate)")
        else:
            print(f"Telecamera {cam_id}: Nessun dato o errore trovato.")