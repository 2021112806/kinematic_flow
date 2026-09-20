# ArticFlow: Dual-Stream Flow Generation with Part Alignment for Articulated 3D Objects

<a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" height=22.5></a>

**ArticFlow** is a dual-stream flow-generation framework for text-conditioned articulated 3D object generation. It models heterogeneous **structural attributes** (parent relations, joint types, joint limits, bounding boxes, joint axes) and continuous **part geometry** with two independent DiTs under separate flow-matching objectives, and establishes part-level correspondence between the two streams with a lightweight **contrastive alignment** mechanism. A separately trained **SDF-guided residual corrector** (Stage II) then refines the generated joint axes and joint limits to reduce motion-dependent interpenetration — without perturbing the generated part geometry. On PartNet-Mobility and PartNet, ArticFlow achieves FID 18.29/18.94 and boundary collision rates of 11.75%/12.43%.

<p align="center">
  <img src="attachment/framework.png" width="100%" alt="ArticFlow Architecture"/>
  <br><em>Figure 1: Overview of ArticFlow. Stage I jointly models structural and geometric flows with part-level alignment, while Stage II applies frozen-SDF-guided residual rectification to reduce motion interpenetration.</em>
</p>

## Key Features

- **Dual-Stream Flow Generation**: Structural and geometric streams are modeled by two independent DiTs (6-layer structural, 12-layer geometric) with attribute-specific embeddings and separate flow-matching objectives, respecting the distinct data distributions of discrete-topology/continuous-kinematic structure versus high-dimensional continuous shape.
- **Part-Level Contrastive Alignment**: A symmetric InfoNCE objective associates corresponding structural and geometric features per part without forcing the two streams into the same representation distribution.
- **SDF-Guided Residual Physical Rectification**: A separately trained part-wise MLP corrector adjusts joint axes and joint limits using penetration energy and its gradient from a frozen SDF, preserving the learned structural and geometric distributions.
- **Strong Generation Quality**: Lowest FID and collision rates among evaluated baselines on PartNet-Mobility and PartNet (FID 18.29/18.94, BCR 11.75%/12.43%, MCR 8.32%/8.96%).

## Method

### Stage I: Dual-Stream Generation and Part-level Alignment

- **Structural stream**: the sequence `K = {n_i}`, `n_i = [fa_i, j_i, l_i, b_i, a_i]` (parent index, joint type, joint limits, bounding box, joint axis) is mapped to attribute-specific embeddings, noised along linear flow trajectories `x_t = (1-t)x_0 + t x_T`, and processed by the structural DiT with attribute-specific velocity heads (L_kin).
- **Geometric stream**: each part is encoded by a frozen TRELLIS encoder into a latent code `z_i`; the geometric DiT predicts the velocity field `v_theta(G_t, t, c)` in this frozen latent space (L_geo).
- **Part-level alignment**: final hidden features of both DiTs are projected into a shared space, and a symmetric InfoNCE loss `L_con` matches corresponding structure-geometry part pairs. Stage I optimizes `L_kin + L_geo + lambda * L_con`.

### Stage II: SDF-guided Residual Physical Rectification

After Stage I is trained, both DiTs and the TRELLIS encoder-decoder are frozen. For the rectifiable articulation state `y = {a_i, l_i}` (joint axes and limits):

| Component | Description | Paper |
|-----------|-------------|-------|
| **Frozen SDF (PEBE)** | Pretrained oriented quadratic SDF primitives `{(mu_k, S_k, epsilon_k)}` predicted per part from its geometric latent code | Sec. 2.3 |
| **Penetration energy `E_pen`** | Average of `[-phi]_+` over `S` sampled articulation states and evaluated surface points; energy and gradient are detached as collision-aware response `r_col(y) = [E_pen, grad_y E_pen]` | Eq. 6-7 |
| **Residual corrector `R_psi`** | Shared part-wise MLP; per-part input `[a_i, l_i, grad_{a_i} E, grad_{l_i} E, E]`, output `[Delta a_i, Delta l_i]`; corrected axes are re-normalized and limits projected back to valid ranges | Eq. 8 |
| **Training objective** | `L_rect = E_pen(y') + alpha * ||Delta y||_2^2`, trained on outputs of the frozen generator from the training split | Eq. 9 |

## Experimental Results

### Comparison with State-of-the-Art (Table 1)

Main results on PartNet-Mobility (PM) and PartNet (PN). CD values are reported as in the paper; BCR is the boundary collision rate (%), MCR the mesh collision rate (%), and MPD the mean penetration depth. Bold marks the best result per dataset and metric.

| Method | FID (PM) ↓ | CLIP (PM) ↑ | CD (PM) ↓ | BCR (PM, %) ↓ | MCR (PM, %) ↓ | MPD (PM) ↓ | FID (PN) ↓ | CLIP (PN) ↑ | CD (PN) ↓ | BCR (PN, %) ↓ | MCR (PN, %) ↓ | MPD (PN) ↓ |
|--------|-----------|-------------|-----------|---------------|---------------|------------|-----------|-------------|-----------|---------------|---------------|------------|
| MVDream | 19.63 | **81.82** | **4.68** | 14.75 | 12.84 | 0.034 | 20.45 | **80.56** | 4.84 | 15.68 | 13.62 | 0.037 |
| FreeArt3D | 20.15 | 79.04 | 5.03 | 15.95 | 13.90 | 0.038 | 21.08 | 78.15 | 5.21 | 16.88 | 14.75 | 0.041 |
| CAGE | 23.98 | 77.55 | 6.30 | 19.62 | 17.85 | 0.057 | 25.14 | 76.38 | 6.52 | 20.85 | 18.90 | 0.062 |
| ArtFormer | 23.19 | 73.18 | 5.27 | 18.66 | 16.42 | 0.051 | 24.53 | 72.05 | 5.44 | 19.58 | 17.20 | 0.055 |
| **ArticFlow (Ours)** | **18.29** | 80.33 | 4.71 | **11.75** | **8.32** | **0.018** | **18.94** | 79.87 | **4.79** | **12.43** | **8.96** | **0.021** |

> MVDream retains higher CLIP similarity and slightly lower CD on PM; ArticFlow achieves the lowest FID, BCR, MCR, and MPD on both datasets. Relative to CAGE, BCR decreases from 19.62% to 11.75% on PM and from 20.85% to 12.43% on PN.

### Joint-Type Breakdown

Collision reduction is consistent across joint categories (BCR, %):

| Joint type | PM ↓ | PN ↓ |
|------------|------|------|
| Revolute | 9.47 | 10.16 |
| Prismatic | 12.83 | 13.56 |

### Ablation: Dual-Stream Generation and Alignment (Table 2)

Stage I ablations on StorageFurniture (PM / PN):

| Variant | FID ↓ | CD ↓ | Parent Acc ↑ | Joint Acc ↑ | Part R@1 ↑ |
|---------|-------|------|--------------|-------------|------------|
| Single stream | 24.82/25.64 | 5.68/5.85 | 78.4/76.8 | 81.7/80.2 | 62.5/60.8 |
| Shared head | 20.35/21.14 | 4.95/5.08 | 82.6/81.3 | 85.2/84.1 | 81.4/79.8 |
| w/o alignment | 27.33/28.45 | 5.42/5.58 | 89.1/88.0 | 91.5/90.4 | 31.6/29.8 |
| **Full** | **18.45/19.12** | **4.65/4.74** | **92.4/91.3** | **94.6/93.8** | **85.7/84.2** |

### Ablation: Residual Physical Rectification (Table 3)

Stage II ablations on StorageFurniture (PM / PN). FID/CLIP/CD are omitted because the corrector does not modify part geometry.

| Variant | BCR (%) ↓ | MCR (%) ↓ | MPD ↓ | Delta-Axis (deg) ↓ | Delta-Limit ↓ |
|---------|-----------|-----------|-------|--------------------|---------------|
| w/o rectification | 22.54/23.81 | 18.25/19.40 | 0.048/0.052 | 0 | 0 |
| SDF gradient | 17.62/18.45 | 14.30/15.12 | 0.036/0.039 | 4.9/5.1 | 0.10/0.11 |
| w/o gradient cue | 19.35/20.18 | 15.84/16.65 | 0.041/0.045 | 3.2/3.5 | 0.07/0.08 |
| w/o residual reg. | 13.20/13.85 | 9.85/10.42 | 0.023/0.025 | 8.7/9.1 | 0.18/0.19 |
| **Full corrector** | **11.54/12.11** | **8.12/8.68** | **0.017/0.019** | **2.1/2.3** | **0.04/0.05** |

### Qualitative Results

<p align="center">
  <img src="attachment/labdata_icassp.jpg" width="98%" alt="Qualitative comparisons and ablations on PartNet-Mobility"/>
  <br><em>Qualitative comparisons and ablations on PM. Red circles mark interpenetration or other physical artifacts, and blue circles mark geometric degradation.</em>
</p>

#### Generation Showcase

<p align="center">
  <img src="attachment/sample_storage.gif" width="30%" alt="Storage Furniture 1"/>
  <img src="attachment/sample_storage2.gif" width="30%" alt="Storage Furniture 2"/>
  <br><em>Storage furniture with functional hinged doors, drawers, and shelves. Articulated motion respects joint limits with collision-free trajectories.</em>
</p>

<p align="center">
  <img src="attachment/sample_box.gif" width="30%" alt="Box 1"/>
  <img src="attachment/sample_box2.gif" width="30%" alt="Box 2"/>
  <br><em>Containers with hinged lids generated from text prompts.</em>
</p>

<p align="center">
  <img src="attachment/sample_trashcan.gif" width="30%" alt="Trash Can"/>
  <br><em>Trash cans with swing lids and pedal mechanisms.</em>
</p>

## Installation

Tested on Ubuntu 20.04 with Python 3.10 and PyTorch 2.3+ (CUDA 12.1).

```bash
git clone https://github.com/BruceRichard/ArticFlow.git
cd ArticFlow

# Create environment
conda env create -f env.yaml
conda activate artformer

# Build custom CUDA kernels
cd utils/z_to_mesh/utils/libmcubes && python setup.py build_ext --inplace && cd -
cd utils/z_to_mesh/utils/libsimplify && python setup.py build_ext --inplace && cd -

# Optional: Install Blender 4.2.2 for GIF rendering → place in 3rd/blender-4.2.2-linux-x64/
```

## Data Preparation

1. Download [PartNet-Mobility](https://sapien.ucsd.edu/downloads) and PartNet → `data/datasets/0_raw_dataset/`
2. Run preprocessing pipeline:

```bash
# Stage 1: Extract meshes + kinematic info from raw PartNet
python data/process_data_script/1_extract_from_raw_dataset.py

# Stage 2: SDF samples for VAE
python data/process_data_script/2.1_generate_gensdf_dataset.py
python data/process_data_script/2.2_generate_diff_dataset.py

# Stage 3: Text descriptions (GPT-4o synthesizes descriptions from structured metadata)
python data/process_data_script/3.0_generate_text_used_image.py
python data/process_data_script/3.1_generate_text_condition.py
python data/process_data_script/3.2_generate_encoded_text_condition.py

# Stage 4: GT latent codes (frozen TRELLIS backbone)
python data/process_data_script/5_generate_text_transformer_dataset.py
python data/process_data_script/6_generate_gt_dat_info.py
```

Evaluation uses a 70/10/20 training/validation/test split on categories with revolute and prismatic joints (Safe, Oven, StorageFurniture); data preparation uses Blender.

## Training

Configs in `configs/`. The DiTs are trained on 8× RTX 4090 GPUs for 10,000 optimization steps.

| Stage | Script | Key Config | Output |
|-------|--------|------------|--------|
| 1: Geometry VAE | `train_stage1_vae.py` | `configs/stage1_vae/train.yaml` | TRELLIS-aligned part latents |
| 2: Geometry Flow | `train_stage2_geometry_flow.py` | `configs/stage2_geometry/train_with_flow_matching.yaml` | Part-geometry flow matching |
| 3: Structural DiT | `train_stage3_kinematics.py` | `configs/stage3_kinematics/text-train.yaml` | 6-layer structural DiT (jointly with Stage 2 under `L_kin + L_geo + lambda * L_con`) |
| 4: Residual Corrector (Stage II) | `train_stage4_rectifier.py` | `configs/stage4_rectifier/train.yaml` | Joint axis/limit residual corrector |

Stage I jointly optimizes both DiTs with the flow-matching and contrastive alignment objectives while keeping the TRELLIS encoder-decoder frozen. Stage II freezes the dual-stream generator and trains only the residual corrector `R_psi` with `L_rect` on generator outputs from the training split.

### Training Variants

| Config | Description |
|--------|-------------|
| `text-train.yaml` | Full model with shape prior |
| `text-train-without-shape-prior.yaml` | Ablation: no geometry prior |
| `text-train-without-TPE.yaml` | Ablation: no text-position encoding |
| `image-train.yaml` | Image-conditioned variant |

## Inference

```bash
# End-to-end generation with Stage II residual rectification
python inference.py \
    --config configs/stage3_kinematics/text-eval.yaml \
    --prompt "A wooden storage cabinet with two hinged doors"

# Interactive demo
python run_demo.py --config configs/stage3_kinematics/text-eval.yaml

# Animate results
python viz_animate.py --input outputs/demo/result.dat --output result.gif
```

Stage I first generates the complete structure and geometry. Stage II then loads the trained residual corrector (config key `residual_corrector_checkpoint_path`; rectification is skipped with a log message if no checkpoint is provided) and refines the generated joint axes and limits before mesh export — part geometry is left unchanged.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enable_rectification` | True | Apply Stage II residual rectification |
| `residual_corrector_checkpoint_path` | None | Path to trained `R_psi` checkpoint |
| `n_rectifier_states` | 5 | Sampled articulation states for the penetration energy |

## Evaluation

### Metric Suite

```bash
# Collision metrics (boundary/mesh collision rate, penetration depth)
python evaluate_metrics.py --pred_dir outputs/ --gt_dir dataset/test/ --n_states 10

# Instantiation Distance (pairwise CD matrix)
bash eval/compute_id.sh
```

### Metric Definitions

| Metric | Description | Direction |
|--------|-------------|-----------|
| FID | Frechet Inception Distance on rendered views | lower |
| CLIP | Text-3D cosine similarity (CLIP ViT-L/14) | higher |
| CD | Chamfer Distance (sampled point clouds) | lower |
| BCR | Boundary collision rate: % of samples with boundary IoU above 0.05 | lower |
| MCR | Mesh collision rate: % of objects with interpenetration beyond tolerance (128³ voxelized SDFs) | lower |
| MPD | Mean penetration depth over colliding surface samples | lower |

## Project Structure

```
ArticFlow/
├── models/
│   ├── geometry_vae/           # Stage 1: VAE encoder/decoder
│   ├── geometry_flow/          # Stage 2: geometry flow matching
│   │   ├── flow_matching.py    # CFM / OT scheduler
│   │   ├── geometry.py         # Dual-loss training
│   │   ├── diffusion_wapper.py # DDPM core
│   │   └── mini_encoders.py    # Text / Z condition modules
│   ├── kinematics_net/         # Stage 3: 6-layer structural DiT
│   │   ├── transformer/        # Transformer backbone
│   │   ├── eval/               # Inference pipeline (+ Stage II rectification)
│   │   └── dataloader/         # Structural dataset
│   └── physics_rectifier/      # Stage II: PEBE (frozen SDF) + penetration
│                               # energy + ResidualCorrector (R_psi)
├── configs/                    # Training/eval YAML files
│   └── stage4_rectifier/       # Stage II corrector training config
├── data/process_data_script/   # Preprocessing pipeline
├── utils/                      # Mesh ops, POR CUDA, Blender driver
├── eval/                       # ID matrix, FID, rendering
├── attachment/                 # Figures from the paper + sample GIFs
└── train_stage*.py             # Training entry points (Stages 1-4)
```

## License

MIT License.

## Citation

```bibtex
@inproceedings{zhang2027articflow,
  title={ArticFlow: Dual-Stream Flow Generation with Part Alignment
         for Articulated 3D Objects},
  author={Zhang, Zhaodong and Hu, Ruihan and Zhong, Ziyi and Ruan, Haoqi},
  booktitle={IEEE International Conference on Acoustics, Speech,
             and Signal Processing (ICASSP)},
  year={2027}
}
```
