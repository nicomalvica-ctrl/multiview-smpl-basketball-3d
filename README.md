# Multi-View 3D Human Pose & Shape Reconstruction (SMPL) in Basketball

Pipeline completa di ricostruzione umana 3D multi-vista basata sul modello parametrico **SMPL** (mesh anatomica a 6.890 vertici), collocata nel sistema di riferimento metrico reale del campo da basket (coordinate in metri, parquet a quota $Z = 0$).

Il progetto è articolato in due fasi che condividono lo stesso nucleo matematico (`smpl_setup.py`, `camera_model.py`, `triangulation.py`, `optimizer.py`):
1. **Fase 1 (`fase_1_single_player/`):** sviluppo e validazione su singolo atleta (4 telecamere sincronizzate, 7 scene da 48 frame, confronto esterno con sistema ottico **Qualisys MoCap**).
2. **Fase 2 (`fase_2_multi_player/`):** scale-up su azioni reali di partita **5 vs 5** (10 giocatori simultanei in campo intero 28×15 m, riprese 4K a 5 FPS, protezioni anti-outlier e gestione della desincronizzazione hardware di `out5`).

---

## Struttura della Repository

~~~text
multiview-smpl-basketball-3d/
├── README.md
├── .gitignore
├── docs/
│   ├── guida_completa_fase_1.txt      # Documentazione tecnica e scelte progettuali Fase 1
│   └── guida_completa_fase_2.txt      # Documentazione tecnica, ablazioni e confronto Fase 2
├── fase_1_single_player/
│   ├── src/                           # 10 moduli Python (BA, triangolazione, fitting SMPL, validazione, rendering)
│   └── requirements.txt
└── fase_2_multi_player/
    ├── src/                           # 10 moduli Python adattati allo scenario multi-player 5 vs 5
    └── requirements.txt
~~~

---

## Caratteristiche Principali

* **Bundle Adjustment globale Two-Pass (SciPy TRF):** ricalibra congiuntamente estrinseci e intrinseci di tutte le telecamere combinando i corner fissi del campo ($Z = 0$) con i giunti 3D di consenso (Leave-One-Out), riducendo l'errore 2D sui giunti del **63.7%** in Fase 1 e del **53.9%** in Fase 2.
* **Triangolazione 3D robusta:** consenso Leave-One-Out + raffinamento IRLS di Cauchy ($\sigma = 16$ px), estesa in Fase 2 con 5 barriere anti-outlier (cheiralità/volume campo, Pair Fallback, coerenza radiale e pruning cinematico delle lunghezze ossee).
* **Retargeting anatomico e fitting SMPL 3D+2D:** calibrazione unica per sequenza della corporatura (`betas[0:4]`) su catene ossee invarianti e di 6 parametri topologici per tradurre i giunti SMPL/COCO-17 nello scheletro canonico a 18 giunti; ottimizzazione articolare su $SO(3)$ con prior biomeccanici e vincolo pavimento.
* **Diagnostica della desincronizzazione hardware (Fase 2):** dimostrazione tramite test Leave-One-Camera-Out di un ritardo di **+48.3 ms** su `out5`, gestito con strategia asimmetrica (6 camere nel Bundle Adjustment per ancorare il campo, 5 camere sincronizzate in triangolazione e fitting).
* **Rendering headless 3D & 2D:** proiezione con distorsione reale sui filmati originali, vista 3D tattica del campo in OpenCV/NumPy (senza dipendenze OpenGL/X11) ed esportazione `.obj`/`.mtl` pronta per Blender/MeshLab.

---

## Risultati Consolidati

| Fase | Setup | W-MPJPE (mm) | RA-MPJPE (mm) | PA-MPJPE (mm) | 2D MPJPE (px) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Fase 1** | 7 scene, 1 atleta, 4 cam (336 frame) | **27.05** | 26.29 | 24.69 | 7.65 |
| **Fase 1 (Qualisys)** | `mocap_1.coco` vs MoCap ottico `Nick_2.mat` | **36.55** | 32.15 | 29.56 | — |
| **Fase 2** | 4 scene, 10 atleti, 5 cam 4K (200 player-frame) | **41.65** | 41.71 | 39.59 | 15.63 *(12.76 su 3 scene pulite)* |

---

## Esecuzione Rapida

I dataset (`data/`), i pesi del modello SMPL (`models/`) e gli output generati (`output/`) sono esclusi dal versionamento tramite `.gitignore`.

### Fase 1 (Single-Player)
~~~bash
cd fase_1_single_player/src
python bundle_adjustment.py
python run_pipeline.py && python validate.py
python plot_skeleton_topologies.py --scene mocap_1.coco --frame 0001
~~~

### Fase 2 (Multi-Player 5 vs 5)
~~~bash
cd fase_2_multi_player/src
python bundle_adjustment.py
python run_pipeline.py && python validate.py
python plot_skeleton_topologies.py --scene hpe_09.coco --player White_27 --frame 0001
~~~
