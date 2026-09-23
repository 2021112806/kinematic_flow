# ArticFlow: Dual-Stream Flow Generation with Part Alignment for Articulated 3D Objects

<a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" height=22.5></a>

**ArticFlow** is a dual-stream flow-generation framework for text-conditioned articulated 3D object generation. It models heterogeneous **structural attributes** (parent relations, joint types, joint limits, bounding boxes, joint axes) and continuous **part geometry** with two independent DiTs under separate flow-matching objectives, and establishes part-level correspondence between the two streams with a lightweight **contrastive alignment** mechanism. A **geometry-constrained structure refinement** stage (Stage II) then adjusts the generated joint axes and joint limits using SDF-derived cues from the fixed decoded geometry — without modifying the part shapes. On PartNet-Mobility and PartNet, ArticFlow achieves FID scores of 18.29 and 18.94, BCRs of 11.75% and 12.43%, and mesh collision rates of 8.32% and 8.96%.

<p align="center">
  <img src="attachment/framework.png" width="100%" alt="ArticFlow Architecture"/>
  <br><em>Figure 1: Overview of ArticFlow. Stage I learns independent structural and geometric flows with part-level alignment, while Stage II performs geometry-constrained structure refinement to improve motion compatibility.</em>
</p>

## Key Features

- **Dual-Stream Flow Generation**: Structural and geometric streams are modeled by two independent DiTs (6-layer structural, 12-layer geometric) with attribute-specific embeddings and separate flow-matching objectives, respecting the distinct data distributions of discrete-topology/continuous-kinematic structure versus high-dimensional continuous shape.
- **Part-Level Contrastive Alignment**: A symmetric InfoNCE objective associates corresponding structural and geometric features per part without requiring a shared generative latent space.
- **Geometry-Constrained Structure Refinement**: A separately trained part-wise refinement network adjusts joint axes and joint limits using penetration energy and its gradient from an SDF evaluator constructed from the fixed decoded geometry, preserving the generated part shapes.
- **Strong Generation Quality**: Best FID, CD, BCR, MCR, and MPD among evaluated baselines on PartNet-Mobility and PartNet, plus the highest CLIP score on PartNet-Mobility (FID 18.29/18.94, CLIP 83.33 on PM, BCR 11.75%/12.43%, MCR 8.32%/8.96%).

## Method

### Stage I: Dual-Stream Generation and Part-level Alignment

- **Structural stream**: the sequence `K = {n_i}`, `n_i = [fa_i, j_i, l_i, b_i, a_i]` (parent index, joint type, joint limits, bounding box, joint axis) is mapped to attribute-specific embeddings, noised along linear flow trajectories `x_t = (1-t)x_0 + t x_T`, and processed by the structural DiT with attribute-specific velocity heads (L_kin).
- **Geometric stream**: each part is encoded by the frozen TRELLIS encoder into a latent code `z_i`; the geometric DiT predicts the velocity field `v_theta(G_t, t, c)` in this frozen latent space (L_geo).
- **Joint training**: both streams use the same sampled flow time `t` and text condition `c`, while their timestep embeddings and cross-attention layers are parameterized independently.
- **Part-level alignment**: final hidden features of both DiTs are projected into a shared space, and a symmetric InfoNCE loss `L_con` matches corresponding structure-geometry part pairs. Stage I optimizes `L_kin + L_geo + lambda * L_con`.

### Stage II: Geometry-Constrained Structure Refinement

After Stage I is trained, both DiTs and the TRELLIS encoder-decoder are frozen, and the generated part geometries are decoded and assembled according to the predicted structure. For the refinable structural state `y = {a_i, l_i}` (joint axes and limits):

| Component | Description | Paper |
|-----------|-------------|-------|
| **Frozen SDF evaluator (PEBE)** | SDF primitives `{(mu_k, S_k, epsilon_k)}` predicted per part from its geometric latent code; measures interpenetration along the predicted motion | Sec. 2.3 |
| **Penetration energy `E_pen`** | For each interacting part pair, surface samples from one part are transformed under sampled articulation states and queried against the SDF of the other part; average of `[-phi]_+` over `S` states and evaluated points. Energy and gradient are detached as collision-aware response `r_col(y) = [E_pen, grad_y E_pen]` | Eq. 6-7 |
| **Refinement network `R_psi`** | Shared part-wise MLP; per-part input `[a_i, l_i, grad_{a_i} E, grad_{l_i} E, E]`, output `[Delta a_i, Delta l_i]`; corrected axes are re-normalized and limits projected back to valid ranges | Eq. 8 |
| **Training objective** | `L_rect = E_pen(y') + alpha * ||Delta y||_2^2`, trained on outputs of the frozen generator from the training split | Eq. 9 |

## Experimental Results

### Comparison with State-of-the-Art (Table 1)

Main results on PartNet-Mobility (PM) and PartNet (PN). BCR is the boundary collision rate (%), MCR the mesh collision rate (%), and MPD the mean penetration depth. Bold marks the best result per dataset and metric.

| Method | FID (PM) ↓ | CLIP (PM) ↑ | CD (PM) ↓ | BCR (PM, %) ↓ | MCR (PM, %) ↓ | MPD (PM) ↓ | FID (PN) ↓ | CLIP (PN) ↑ | CD (PN) ↓ | BCR (PN, %) ↓ | MCR (PN, %) ↓ | MPD (PN) ↓ |
|--------|-----------|-------------|-----------|---------------|---------------|------------|-----------|-------------|-----------|---------------|---------------|------------|
| NAP | 26.42 | 74.85 | 7.15 | 22.38 | 19.82 | 0.068 | 27.80 | 73.62 | 7.38 | 23.65 | 20.95 | 0.073 |
| CAGE | 23.98 | 77.55 | 6.30 | 19.62 | 17.85 | 0.057 | 25.14 | 76.38 | 6.52 | 20.85 | 18.90 | 0.062 |
| ArtFormer | 23.19 | 73.18 | 5.27 | 18.66 | 16.42 | 0.051 | 24.53 | 72.05 | 5.44 | 19.58 | 17.20 | 0.055 |
| MIDGArD | 19.63 | 81.82 | 4.68 | 14.75 | 12.84 | 0.034 | 20.45 | **80.56** | 4.84 | 15.68 | 13.62 | 0.037 |
| **ArticFlow (Ours)** | **18.29** | **83.33** | **3.71** | **11.75** | **8.32** | **0.018** | **18.94** | 79.87 | **4.79** | **12.43** | **8.96** | **0.021** |

> ArticFlow achieves the best FID, CD, BCR, MCR, and MPD on both datasets, and the highest CLIP score on PM. MIDGArD achieves a slightly higher CLIP score on PN (80.56 vs. 79.87), whereas ArticFlow provides stronger geometric quality and lower collision rates overall.

### Ablation: Dual-Stream Generation and Part-level Alignment (Table 2)

Stage I ablations on PartNet-Mobility, averaged over representative articulated-object categories (Safe, Oven, StorageFurniture):

| Variant | FID ↓ | CD ↓ | Parent Acc ↑ | Joint Acc ↑ | Part R@1 ↑ |
|---------|-------|------|--------------|-------------|------------|
| Single stream | 24.82 | 5.68 | 78.4 | 81.7 | 62.5 |
| Shared attr. head | 20.35 | 4.95 | 82.6 | 85.2 | 81.4 |
| w/o alignment | 27.33 | 5.42 | 89.1 | 91.5 | 31.6 |
| **Full** | **18.45** | **4.65** | **92.4** | **94.6** | **85.7** |

### Ablation: Geometry-Constrained Structure Refinement (Table 3)

Stage II ablations on PartNet-Mobility, averaged over the same representative categories. FID/CLIP/CD are omitted because refinement does not modify part geometry.

| Variant | BCR (%) ↓ | MCR (%) ↓ | MPD ↓ | ΔAxis | ΔLimit |
|---------|-----------|-----------|-------|-------|--------|
| w/o rectification | 22.54 | 18.25 | 0.048 | -- | -- |
| SDF gradient | 17.62 | 14.30 | 0.036 | 4.9 | 0.10 |
| w/o gradient cue | 19.35 | 15.84 | 0.041 | 3.2 | 0.07 |
| w/o residual reg. | 13.20 | 9.85 | 0.023 | 8.7 | 0.18 |
| **Full refinement** | **11.54** | **8.12** | **0.017** | 2.1 | 0.04 |

### Qualitative Results

<p align="center">
  <img src="attachment/data.png" width="98%" alt="Qualitative comparison"/>
  <br><em>Qualitative comparison. Colors and arrows denote movable parts and motion directions.</em>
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

# Stage 3: Text descriptions (a multimodal LLM is prompted with structured object metadata)
python data/process_data_script/3.0_generate_text_used_image.py
python data/process_data_script/3.1_generate_text_condition.py
python data/process_data_script/3.2_generate_encoded_text_condition.py

# Stage 4: GT latent codes (frozen TRELLIS backbone)
python data/process_data_script/5_generate_text_transformer_dataset.py
python data/process_data_script/6_generate_gt_dat_info.py
```

Evaluation uses a 90/5/5 training/validation/test split on categories with revolute and prismatic joints (Safe, Oven, StorageFurniture); for PartNet, articulation annotations are transferred via cross-dataset instance alignment with matching CAD geometries in PartNet-Mobility. Data preparation uses Blender.

## Training

Configs in `configs/`. The DiTs are trained on 8× RTX 4090 GPUs for 10,000 optimization steps.

| Stage | Script | Key Config | Output |
|-------|--------|------------|--------|
| 1: Geometry VAE | `train_stage1_vae.py` | `configs/stage1_vae/train.yaml` | TRELLIS-aligned part latents |
| 2: Geometry Flow | `train_stage2_geometry_flow.py` | `configs/stage2_geometry/train_with_flow_matching.yaml` | Part-geometry flow matching |
| 3: Structural DiT | `train_stage3_kinematics.py` | `configs/stage3_kinematics/text-train.yaml` | 6-layer structural DiT (jointly with Stage 2 under `L_kin + L_geo + lambda * L_con`) |
| 4: Structure Refinement (Stage II) | `train_stage4_rectifier.py` | `configs/stage4_rectifier/train.yaml` | Joint axis/limit refinement network |

Stage I jointly optimizes both DiTs with the flow-matching and contrastive alignment objectives (`lambda = 0.9`, `lambda_q = 1`, `tau = 0.07`) while keeping the TRELLIS encoder-decoder frozen. Stage II freezes the dual-stream generator and trains only the refinement network `R_psi` with `L_rect` (`alpha = 0.1`) on generator outputs from the training split.

### Training Variants

| Config | Description |
|--------|-------------|
| `text-train.yaml` | Full model with shape prior |
| `text-train-without-shape-prior.yaml` | Ablation: no geometry prior |
| `text-train-without-TPE.yaml` | Ablation: no text-position encoding |
| `image-train.yaml` | Image-conditioned variant |

## Inference

```bash
# End-to-end generation with Stage II structure refinement
python inference.py \
    --config configs/stage3_kinematics/text-eval.yaml \
    --prompt "A wooden storage cabinet with two hinged doors"

# Interactive demo
python run_demo.py --config configs/stage3_kinematics/text-eval.yaml

# Animate results
python viz_animate.py --input outputs/demo/result.dat --output result.gif
```

Stage I first generates the complete structure and geometry. Stage II then loads the trained refinement network (config key `residual_corrector_checkpoint_path`; refinement is skipped with a log message if no checkpoint is provided) and refines the generated joint axes and limits before mesh export — part geometry is left unchanged.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enable_rectification` | True | Apply Stage II structure refinement |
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
│   │   ├── eval/               # Inference pipeline (+ Stage II refinement)
│   │   └── dataloader/         # Structural dataset
│   └── physics_rectifier/      # Stage II: PEBE (frozen SDF) + penetration
│                               # energy + ResidualCorrector (R_psi)
├── configs/                    # Training/eval YAML files
│   └── stage4_rectifier/       # Stage II refinement training config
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
  author={Zhang, Zhaodong and Zhong, Ziyi and Ruan, Haoqi and Hu, Ruihan},
  booktitle={IEEE International Conference on Acoustics, Speech,
             and Signal Processing (ICASSP)},
  year={2027}
}
```
