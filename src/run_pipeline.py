import os
import cv2
import torch
import numpy as np

from smpl_setup import SMPLWrapper
from optimizer import SMPLOptimizer
# 1. Importa la classe corretta del nuovo DataLoader
from data_loader import DataLoaderStaticImages

def save_obj(filename, vertices, faces):
    """
    Funzione di supporto per salvare una mesh 3D in formato standard .obj
    """
    with open(filename, 'w') as fp:
        for v in vertices:
            fp.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for f in faces:
            # Gli indici in OBJ partono da 1 (anziché 0)
            fp.write(f"f {f[0]+1} {f[1]+1} {f[2]+1}\n")

def run_reconstruction_pipeline(sequence_name='hpe_1'):
    print(f"--- Avvio Pipeline di Ricostruzione 3D con Esportazione OBJ per: {sequence_name} ---")
    
    # 1. Percorsi delle cartelle basati sulle immagini statiche
    base_dir = ".."
    output_dir = os.path.join(base_dir, "output", sequence_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. Inizializza il DataLoader Statico puntando alla cartella corretta
    json_path = os.path.join(base_dir, "data", "visual", "static_images", "_annotations.coco.json")
    images_dir = os.path.join(base_dir, "data", "visual", "static_images")
    
    loader = DataLoaderStaticImages(json_path, images_dir)
    
    # 3. Estrai i dati sincronizzati usando il metodo statico per la camera 1 di riferimento
    print(f"[INFO] Caricamento dati statici dal disco per la telecamera 1...")
    extracted_data = loader.align_and_extract_static(camera_id=1)
    
    if not extracted_data:
        print("[ERRORE] Nessun dato estratto dal DataLoader. Impossibile procedere.")
        return
    
    # 4. Inizializziamo il wrapper SMPL e l'ottimizzatore
    smpl_wrapper = SMPLWrapper()
    optimizer = SMPLOptimizer(smpl_wrapper)
    
    # Recuperiamo le facce fisse della mesh SMPL (topologia corporea)
    faces = smpl_wrapper.smpl.faces
    
    print(f"[INFO] Inizio elaborazione ed esportazione mesh 3D...")
    
    # Iteriamo sui dati statici caricati
    for frame_idx, data_packet in enumerate(extracted_data):
        print(f"\n--- Elaborazione Frame {frame_idx} (File: {data_packet.get('file_name', 'N/D')} ) ---")
        
        # Estraiamo i keypoints 2D dal pacchetto dati
        keypoints_2d = data_packet['keypoints'] 
        
        # Target 3D simulato basato sul template per il loop
        with torch.no_grad():
            dummy_target_3d = smpl_wrapper.forward()['coco_joints'].clone() + torch.randn(1, 17, 3, device=smpl_wrapper.device) * 0.03
        
        # 5. Fitting Multi-Vista
        final_mesh, optimized_params = optimizer.fit(
            target_3d_joints=dummy_target_3d,
            num_iters=25,
            lr=0.01
        )
        
        # 6. Salvataggio dei parametri in .pt
        params_file = os.path.join(output_dir, f"frame_{frame_idx:04d}_params.pt")
        torch.save({
            'frame_idx': frame_idx,
            'betas': optimized_params['betas'].cpu(),
            'body_pose': optimized_params['body_pose'].cpu(),
            'global_orient': optimized_params['global_orient'].cpu(),
            'transl': optimized_params['transl'].cpu()
        }, params_file)
        
        # 7. Esportazione della Mesh 3D in formato .obj
        vertices_np = final_mesh['vertices'].detach().cpu().numpy()[0] # [6890, 3]
        obj_file = os.path.join(output_dir, f"frame_{frame_idx:04d}_mesh.obj")
        save_obj(obj_file, vertices_np, faces)
        
        print(f"[OK] Frame {frame_idx} elaborato. Mesh salvata in: {obj_file}")
        
    print("\n--- Pipeline e generazione OBJ completate con successo! ---")

if __name__ == "__main__":
    run_reconstruction_pipeline('hpe_1')