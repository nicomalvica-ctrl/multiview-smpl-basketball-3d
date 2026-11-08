import inspect
from collections import namedtuple

# 1. Patch di compatibilità per Python 3.11+ (necessario per chumpy)
if not hasattr(inspect, 'getargspec'):
    ArgSpec = namedtuple('ArgSpec', ['args', 'varargs', 'keywords', 'defaults'])
    def getargspec_fix(func):
        spec = inspect.getfullargspec(func)
        return ArgSpec(spec.args, spec.varargs, spec.varkw, spec.defaults)
    inspect.getargspec = getargspec_fix

import numpy as np

# 2. Patch di compatibilità per NumPy 2.x
for attr, val in [
    ('bool', bool), ('int', int), ('float', float), ('complex', complex),
    ('object', object), ('unicode', str), ('str', str),
    ('nan', float('nan')), ('inf', float('inf'))
]:
    if not hasattr(np, attr):
        setattr(np, attr, val)

import os
import torch
import smplx
import traceback

class SMPLWrapper:
    """
    Gestisce l'istanziazione del modello SMPL e il mapping (Joint Regressor)
    per la stima della posa umana.
    """
    
    def __init__(self, model_folder='../models', gender='male', model_type='smpl'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"--- Inizializzazione Modello {model_type.upper()} su {self.device} ---")
        
        try:
            self.smpl = smplx.create(
                model_path=model_folder,
                model_type=model_type,
                gender=gender,
                batch_size=1,
                use_pca=False,
                ext='pkl'
            ).to(self.device)
            
            # Ricaviamo il numero di vertici in modo sicuro dal template base
            num_vertices = self.smpl.v_template.shape[0]
            print(f"[OK] Layer SMPL creato: {num_vertices} vertici 3D caricati correttamente.")
        except Exception as e:
            print(f"\n[ERRORE DETTAGLIATO]: {e}\n")
            traceback.print_exc()
            raise e

        # Joint Regressor (cerca in ../models/)
        self.regressor_path = os.path.join(model_folder, 'J_regressor_coco.npy')
        if os.path.exists(self.regressor_path):
            regressor_np = np.load(self.regressor_path)
            
            # LETTURA DINAMICA: Otteniamo il numero di giunti direttamente dal file
            self.num_joints = regressor_np.shape[0] 
            
            self.coco_regressor = torch.tensor(regressor_np, dtype=torch.float32).to(self.device)
            print(f"[OK] Matrice di regressione COCO caricata con successo ({self.num_joints} giunti rilevati).")
        else:
            print(f"[ATTENZIONE] Matrice di regressione non trovata in {self.regressor_path}.")
            self.coco_regressor = None
            self.num_joints = 0

    def forward(self, shape_beta=None, pose_theta=None, global_orient=None, transl=None):
        if shape_beta is None: shape_beta = torch.zeros(1, 10).to(self.device)
        if pose_theta is None: pose_theta = torch.zeros(1, 23, 3).to(self.device)
        if global_orient is None: global_orient = torch.zeros(1, 1, 3).to(self.device)
        if transl is None: transl = torch.zeros(1, 3).to(self.device)

        output = self.smpl(
            betas=shape_beta,
            body_pose=pose_theta,
            global_orient=global_orient,
            transl=transl
        )
        
        vertices = output.vertices 
        
        if self.coco_regressor is not None:
            # Moltiplicazione matriciale: Regressore (J, V) x Vertici (Batch, V, 3) = Giunti (Batch, J, 3)
            coco_joints = torch.matmul(self.coco_regressor, vertices)
        else:
            coco_joints = None
            
        return {
            'vertices': vertices,
            'native_joints': output.joints,
            'coco_joints': coco_joints
        }

if __name__ == "__main__":
    try:
        model_setup = SMPLWrapper()
        out = model_setup.forward()
        
        print("\nTEST FORWARD PASS:")
        print(f"- Tensore Vertici: {out['vertices'].shape}")
        if out['coco_joints'] is not None:
            print(f"- Tensore Giunti COCO estratti dalla mesh: {out['coco_joints'].shape}")
            print("\n[SUCCESSO] Il wrapper SMPL è operativo e pronto per lo Step 5.")
            
    except Exception as e:
        print(f"\n[INFO] Test fallito: {e}")