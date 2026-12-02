import inspect
import os
import traceback
import warnings
from collections import namedtuple

# 1. Patch di compatibilità per Python 3.11+ (necessario per chumpy)
if not hasattr(inspect, 'getargspec'):
    ArgSpec = namedtuple('ArgSpec', ['args', 'varargs', 'keywords', 'defaults'])

    def getargspec_fix(func):
        spec = inspect.getfullargspec(func)
        return ArgSpec(spec.args, spec.varargs, spec.varkw, spec.defaults)

    inspect.getargspec = getargspec_fix

import numpy as np

# 2. Patch di compatibilità per NumPy 1.24+/2.x (silenzia i FutureWarning su np.object/np.str)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    for _attr, _val in [
        ('bool', bool), ('int', int), ('float', float), ('complex', complex),
        ('object', object), ('unicode', str), ('str', str),
        ('nan', float('nan')), ('inf', float('inf')),
    ]:
        if _attr not in np.__dict__:
            setattr(np, _attr, _val)

import torch
import smplx


class SMPLWrapper:
    """
    Gestisce l'istanziazione del modello SMPL (neutral, male, female) e il mapping
    tramite Joint Regressor COCO per la stima della posa umana 3D.
    """

    def __init__(self, model_folder='../models', gender='neutral', model_type='smpl'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.gender = gender
        print(f"--- Inizializzazione Modello {model_type.upper()} ({gender.upper()}) su {self.device} ---")

        try:
            self.smpl = smplx.create(
                model_path=model_folder,
                model_type=model_type,
                gender=gender,
                batch_size=1,
                use_pca=False,
                ext='pkl'
            ).to(self.device)

            num_vertices = self.smpl.v_template.shape[0]
            print(f"[OK] Layer SMPL ({gender}) creato: {num_vertices} vertici 3D caricati.")
        except Exception as e:
            print(f"\n[ERRORE DETTAGLIATO]: {e}\n")
            traceback.print_exc()
            raise e

        self.regressor_path = os.path.join(model_folder, 'J_regressor_coco.npy')
        if os.path.exists(self.regressor_path):
            regressor_np = np.load(self.regressor_path)
            self.num_joints = regressor_np.shape[0]
            self.coco_regressor = torch.tensor(regressor_np, dtype=torch.float32).to(self.device)
            print(f"[OK] Matrice di regressione COCO caricata ({self.num_joints} giunti rilevati).")
        else:
            print(f"[ATTENZIONE] Matrice di regressione non trovata in {self.regressor_path}.")
            self.coco_regressor = None
            self.num_joints = 0

    def forward(self, shape_beta=None, pose_theta=None, global_orient=None, transl=None):
        if shape_beta is None:
            shape_beta = torch.zeros(1, 10, device=self.device)
        if pose_theta is None:
            pose_theta = torch.zeros(1, 23, 3, device=self.device)
        if global_orient is None:
            global_orient = torch.zeros(1, 1, 3, device=self.device)
        if transl is None:
            transl = torch.zeros(1, 3, device=self.device)

        output = self.smpl(
            betas=shape_beta,
            body_pose=pose_theta,
            global_orient=global_orient,
            transl=transl
        )

        vertices = output.vertices
        coco_joints = torch.matmul(self.coco_regressor, vertices) if self.coco_regressor is not None else None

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
            print("\n[OK] Il wrapper SMPL è operativo.")
    except Exception as e:
        print(f"\n[ERRORE] Test fallito: {e}")
