import json
import cv2
import os

class DataLoaderStaticImages:
    def __init__(self, annotations_path, images_dir):
        """
        Inizializza il DataLoader che legge direttamente le immagini .jpg dalla cartella.
        
        Args:
            annotations_path (str): Percorso al file _annotations.coco.json
            images_dir (str): Percorso alla cartella contenente le immagini .jpg 
        """
        self.annotations_path = annotations_path
        self.images_dir = images_dir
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
        """
        if image_id not in self.image_to_annotations:
            return None
            
        # FIX 1: Cerchiamo in modo dinamico l'annotazione che ha i keypoints (category_id == 1)
        # invece di hardcodare l'indice [0] che causa la perdita dei frame.
        valid_ann = None
        for ann in self.image_to_annotations[image_id]:
            if ann.get('category_id') == 1:
                valid_ann = ann
                break # Trovata l'annotazione corretta per questa persona
                
        if not valid_ann:
             return None
             
        bbox = valid_ann.get('bbox') 
        raw_keypoints = valid_ann.get('keypoints') 
        
        filtered_keypoints = []
        if raw_keypoints:
             for i in range(0, len(raw_keypoints), 3):
                 x = raw_keypoints[i]
                 y = raw_keypoints[i+1]
                 v = raw_keypoints[i+2]
                 
                 # FIX 2: Usiamo v == 2. In questo modo scartiamo i keypoints occlusi (v=1)
                 # come richiesto dai tuoi commenti, mantenendo la baseline pulita.
                 if v == 2: 
                     filtered_keypoints.append((x, y, v))
                 else:
                     filtered_keypoints.append((None, None, 0))
                     
        return {
            'bbox': bbox,
            'keypoints': filtered_keypoints
        }

    def align_and_extract_static(self, camera_id):
        """
        3. Allineamento Dati (Versione Immagini Statiche).
        """
        extracted_pairs = []

        # FIX 3: Usiamo .startswith() al posto di "in" per controllare rigorosamente l'inizio del file
        # ed evitare bug derivanti da collisioni con l'hash generato da Roboflow.
        camera_images = [img for img in self.coco_data['images'] if img['file_name'].startswith(f"out{camera_id}_")]
        
        print(f"Trovati {len(camera_images)} frame (images) per la telecamera {camera_id}.")

        for img_info in camera_images:
            image_id = img_info['id']
            file_name = img_info['file_name'] # Es. 'out4_frame_0004_png.rf.a1bc...jpg'
            
            frame_data = self.get_frame_data(image_id)
            if not frame_data:
                continue

            # Costruiamo il percorso esatto al file immagine fisico
            image_path = os.path.join(self.images_dir, file_name)
            
            if not os.path.exists(image_path):
                print(f"Attenzione: Immagine fisica non trovata sul server: {file_name}")
                continue
                
            # Leggiamo l'immagine dal disco fisso con OpenCV
            frame = cv2.imread(image_path)
            
            if frame is not None:
                extracted_pairs.append({
                    'file_name': file_name, # Memorizziamo il nome file per eventuale debug
                    'image': frame,
                    'bbox': frame_data['bbox'],
                    'keypoints': frame_data['keypoints']
                })
            else:
                print(f"Errore: Impossibile leggere il file immagine: {image_path}")
                
        print(f"Estrazione completata per telecamera {camera_id}. Create {len(extracted_pairs)} coppie [Immagine Statica <-> Annotazione].")
        return extracted_pairs

if __name__ == "__main__":
    # Aggiorna i percorsi puntando alla nuova cartella che hai creato sul server
    JSON_PATH = "../data/visual/static_images/_annotations.coco.json"
    IMAGES_DIR = "../data/visual/static_images/"
    
    loader = DataLoaderStaticImages(JSON_PATH, IMAGES_DIR)
    
    # Lista esplicita delle telecamere utilizzate nel progetto
    cameras = [1, 2, 3, 4, 5, 7]
    
    for cam_id in cameras:
        print(f"\n--- Test caricamento Telecamera {cam_id} (Dati Statici) ---")
        
        # Chiamata al nuovo metodo statico
        data_cam = loader.align_and_extract_static(camera_id=cam_id)
        
        if data_cam and len(data_cam) > 0:
            print(f"Telecamera {cam_id}: OK ({len(data_cam)} coppie caricate dal disco)")
            print(f"Esempio primo file: {data_cam[0]['file_name']}")
        else:
            print(f"Telecamera {cam_id}: Nessun dato o errore trovato.")