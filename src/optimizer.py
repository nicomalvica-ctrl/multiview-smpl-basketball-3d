import torch
import torch.optim as optim
import numpy as np
import os

class SMPLOptimizer:
    """
    Gestisce l'ottimizzazione multi-vista (Fitting) per adattare il modello SMPL
    ai dati 2D/3D dell'atleta (Loss 2D, Loss 3D e Prior Loss).
    """
    def __init__(self, smpl_wrapper, camera_matrices=None):
        self.device = smpl_wrapper.device
        self.smpl_wrapper = smpl_wrapper
        self.camera_matrices = camera_matrices if camera_matrices is not None else []
        
    def project_joints_to_2d(self, joints_3d, camera_matrix):
        """
        Proietta i giunti 3D sulle immagini 2D usando la matrice di proiezione P (3x4).
        joints_3d: Tensor [B, N, 3]
        camera_matrix: Tensor [3, 4] o [B, 3, 4]
        """
        batch_size = joints_3d.shape[0]
        # Coordinate omogenee [B, N, 4]
        ones = torch.ones((batch_size, joints_3d.shape[1], 1), device=self.device)
        joints_3d_homog = torch.cat([joints_3d, ones], dim=-1)
        
        if camera_matrix.ndim == 2:
            camera_matrix = camera_matrix.unsqueeze(0).expand(batch_size, -1, -1)
            
        projections = torch.matmul(camera_matrix, joints_3d_homog.transpose(1, 2)) # [B, 3, N]
        eps = 1e-8
        z = projections[:, 2:3, :] + eps
        uv = projections[:, :2, :] / z # [B, 2, N]
        return uv.transpose(1, 2) # [B, N, 2]

    def compute_loss(self, 
                     optimized_params, 
                     target_3d_joints=None, 
                     target_2d_keypoints_list=None, 
                     camera_matrices=None):
        """
        Calcola la Loss Totale combinando Loss 3D, Loss 2D e Prior Loss.
        """
        betas = optimized_params['betas']
        body_pose = optimized_params['body_pose']
        global_orient = optimized_params['global_orient']
        transl = optimized_params['transl']
        
        # Forward pass del modello SMPL
        output = self.smpl_wrapper.forward(
            shape_beta=betas,
            pose_theta=body_pose,
            global_orient=global_orient,
            transl=transl
        )
        
        coco_joints_3d = output['coco_joints'] # [1, 17, 3]
        loss_total = torch.tensor(0.0, device=self.device)
        
        # 1. Loss 3D (Distanza dai giunti triangolati DLT)
        if target_3d_joints is not None:
            loss_3d = torch.mean(torch.abs(coco_joints_3d - target_3d_joints))
            loss_total = loss_total + 1.0 * loss_3d
            
        # 2. Loss 2D (Reprojection Loss sulle camere)
        if target_2d_keypoints_list is not None and camera_matrices is not None:
            loss_2d = torch.tensor(0.0, device=self.device)
            count = 0
            for cam_idx, cam_matrix in enumerate(camera_matrices):
                if cam_idx < len(target_2d_keypoints_list) and target_2d_keypoints_list[cam_idx] is not None:
                    target_2d = target_2d_keypoints_list[cam_idx]
                    projected_2d = self.project_joints_to_2d(coco_joints_3d, cam_matrix)
                    loss_2d = loss_2d + torch.mean((projected_2d - target_2d) ** 2)
                    count += 1
            if count > 0:
                loss_total = loss_total + 0.1 * (loss_2d / count)
                
        # 3. Loss Prior (Regolarizzazione per evitare pose innaturali)
        loss_prior = torch.sum(betas ** 2) * 0.001 + torch.sum(body_pose ** 2) * 0.0001
        loss_total = loss_total + loss_prior
        
        return loss_total

    def fit(self, target_3d_joints=None, target_2d_keypoints_list=None, camera_matrices=None, num_iters=100, lr=0.01):
        """
        Esegue la discesa del gradiente con l'ottimizzatore Adam.
        """
        betas = torch.zeros(1, 10, device=self.device, requires_grad=True)
        body_pose = torch.zeros(1, 23, 3, device=self.device, requires_grad=True)
        global_orient = torch.zeros(1, 1, 3, device=self.device, requires_grad=True)
        
        # Inizializzazione della traslazione sul bacino 3D dello Step 3
        if target_3d_joints is not None:
            initial_transl = target_3d_joints[:, 0, :] - self.smpl_wrapper.smpl.v_template.mean(dim=0).unsqueeze(0)
            transl = initial_transl.clone().detach().to(self.device).requires_grad_(True)
        else:
            transl = torch.zeros(1, 3, device=self.device, requires_grad=True)
            
        optimizer = optim.Adam([betas, body_pose, global_orient, transl], lr=lr)
        
        print(f"--- Avvio Fitting Multi-Vista ({num_iters} iterazioni) ---")
        
        for iteration in range(num_iters):
            optimizer.zero_grad()
            
            optimized_params = {
                'betas': betas,
                'body_pose': body_pose,
                'global_orient': global_orient,
                'transl': transl
            }
            
            loss = self.compute_loss(
                optimized_params,
                target_3d_joints=target_3d_joints,
                target_2d_keypoints_list=target_2d_keypoints_list,
                camera_matrices=camera_matrices
            )
            
            loss.backward()
            optimizer.step()
            
            if (iteration + 1) % 20 == 0 or iteration == 0:
                print(f"Iterazione [{iteration+1}/{num_iters}] - Loss Totale: {loss.item():.4f}")
                
        with torch.no_grad():
            final_output = self.smpl_wrapper.forward(
                shape_beta=betas,
                pose_theta=body_pose,
                global_orient=global_orient,
                transl=transl
            )
            
        return final_output, {
            'betas': betas.detach(),
            'body_pose': body_pose.detach(),
            'global_orient': global_orient.detach(),
            'transl': transl.detach()
        }

if __name__ == "__main__":
    from smpl_setup import SMPLWrapper
    wrapper = SMPLWrapper()
    optimizer_module = SMPLOptimizer(wrapper)
    
    # Test con dati fittizi
    mock_3d_joints = torch.randn(1, 17, 3, device=wrapper.device) * 0.1
    mock_cam_matrices = [torch.eye(3, 4, device=wrapper.device) for _ in range(2)]
    mock_2d_keypoints = [torch.randn(1, 17, 2, device=wrapper.device) for _ in range(2)]
    
    out, params = optimizer_module.fit(
        target_3d_joints=mock_3d_joints,
        target_2d_keypoints_list=mock_2d_keypoints,
        camera_matrices=mock_cam_matrices,
        num_iters=50,
        lr=0.01
    )
    print("\n[OK] Test Optimizer completato con successo!")
    print(f"- Mesh finale generata: {out['vertices'].shape}")