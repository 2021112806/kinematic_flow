"""Stage II: train the SDF-guided residual corrector R_psi (paper Eq. 8-9).

The Stage I dual-stream generator, the TRELLIS encoder-decoder, and the PEBE
SDF field are all frozen; only the part-wise residual MLP is optimized on
generator outputs from the training split, minimizing
    L_rect = E_pen(y') + alpha * ||Delta y||_2^2.

Training samples are pickled `processed_nodes` produced by the frozen
generator (see Evaluater.inference_dat_file_only). Either point
`cached_gen_dir` to a directory of such .dat/.pkl dumps, or let the script
generate them on the fly with `generator_eval_config` + `prompts_file`.
"""
import json
import pickle
import random
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset

from utils import parse_config_from_args
from utils.mylogging import Log

from models.physics_rectifier import (
    PEBE,
    DifferentiableArticulation,
    ResidualCorrector,
    articulation_state_from_nodes,
    compute_primitives,
    penetration_energy,
    penetration_energy_and_grad,
    rectification_loss,
)


class GeneratedStructuresDataset(Dataset):
    """Pickled `processed_nodes` from the frozen Stage I generator."""

    def __init__(self, cached_gen_dir):
        files = sorted(Path(cached_gen_dir).glob('*.dat'))
        files += sorted(Path(cached_gen_dir).glob('*.pkl'))
        self.samples = []
        for f in files:
            with open(f, 'rb') as fh:
                obj = pickle.load(fh)
            for nodes in self._normalize(obj):
                nodes = self._sanitize(nodes)
                if len(nodes) >= 2:
                    self.samples.append(nodes)
        Log.info('Loaded %d training structures from %s', len(self.samples), cached_gen_dir)

    @staticmethod
    def _normalize(obj):
        if isinstance(obj, dict) and 'data' in obj:
            return [obj['data']]
        if isinstance(obj, list) and obj and isinstance(obj[0], dict) and 'data' in obj[0]:
            return [o['data'] for o in obj]
        return [obj]

    @staticmethod
    def _sanitize(nodes):
        out = []
        for n in nodes:
            out.append({
                'dfn': int(n.get('dfn', len(out) + 1)),
                'dfn_fa': int(n.get('dfn_fa', 0)),
                'joint_data_direction': list(n['joint_data_direction']),
                'joint_data_origin': list(n['joint_data_origin']),
                'limit': list(n['limit']),
                'z': n['z'],
            })
        return out

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def generate_samples(config, device):
    """Generate training structures on the fly with the frozen Stage I generator."""
    import yaml
    from models.kinematics_net.eval import Evaluater

    gen_config = yaml.safe_load(open(config['generator_eval_config']).read())
    gen_config['device'] = device
    gen_config.setdefault('number_of_trial', 1)
    evaluator = Evaluater(gen_config)

    prompts = json.loads(Path(config['prompts_file']).read_text())
    samples = []
    for text in prompts[:config['n_samples']]:
        nodes, _ = evaluator.inference_from_text(text, need_mesh=False)
        nodes = GeneratedStructuresDataset._sanitize(nodes)
        if len(nodes) >= 2:
            samples.append(nodes)
    Log.info('Generated %d training structures on the fly', len(samples))
    return samples


def _to_tensor(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    return torch.tensor(value, dtype=torch.float32, device=device)


def train(config):
    device = config['device']
    torch.manual_seed(config.get('seed', 3407))

    t_cfg = config['train']

    pebe = PEBE(latent_dim=768, num_primitives=config.get('num_primitives', 8)).to(device)
    pebe_ckpt = config.get('pebe_checkpoint_path', None)
    if pebe_ckpt and Path(pebe_ckpt).exists():
        Log.info('Loading frozen PEBE checkpoint from %s', pebe_ckpt)
        pebe.load_state_dict(torch.load(pebe_ckpt, map_location=device))
    pebe.eval()
    for p in pebe.parameters():
        p.requires_grad_(False)

    corrector = ResidualCorrector(**config['corrector']).to(device)
    optimizer = torch.optim.Adam(corrector.parameters(), lr=t_cfg['lr'])
    fk = DifferentiableArticulation()
    ratios = torch.linspace(0.0, 1.0, t_cfg['n_states'], device=device)

    if config.get('cached_gen_dir', None):
        samples = list(GeneratedStructuresDataset(config['cached_gen_dir']))
    else:
        samples = generate_samples(config, device)
    if not samples:
        raise RuntimeError('No training structures available; check cached_gen_dir or prompts_file.')

    run_name = time.strftime("%m-%d-%I%p-%M-%S")
    ckpt_dir = Path(t_cfg['checkpoint_path']) / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    step = 0
    Log.info('Start Stage II corrector training (%d samples, %d epochs)...',
             len(samples), t_cfg['epochs'])
    for epoch in range(t_cfg['epochs']):
        random.shuffle(samples)
        e_before, e_after, n_seen = 0.0, 0.0, 0
        for nodes in samples:
            axes, limits, origins, parent_pos = articulation_state_from_nodes(nodes)
            axes, limits, origins = axes.to(device), limits.to(device), origins.to(device)
            zs = [_to_tensor(n['z'], device) for n in nodes]
            primitives = compute_primitives(pebe, zs)

            e0, g_axes, g_limits = penetration_energy_and_grad(
                primitives, parent_pos, axes, limits, origins,
                n_states=t_cfg['n_states'], num_samples=t_cfg['num_samples'])

            axes_c, limits_c, d_axes, d_limits = corrector.correct(
                axes, limits, g_axes, g_limits, e0)
            transforms = fk(parent_pos, axes_c, limits_c, origins, ratios)
            e_corr = penetration_energy(primitives, transforms, parent_pos,
                                        num_samples=t_cfg['num_samples'])
            loss = rectification_loss(e_corr, d_axes, d_limits, t_cfg['alpha'])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1
            e_before += e0.item()
            e_after += e_corr.item()
            n_seen += 1

            if step % t_cfg['log_freq'] == 0:
                Log.info('epoch %d step %d | loss %.6f | E_pen %.6f -> %.6f',
                         epoch, step, loss.item(), e0.item(), e_corr.item())
            if step % t_cfg['save_freq'] == 0:
                torch.save(corrector.state_dict(), ckpt_dir / f'corrector_step{step}.pth')

        Log.info('epoch %d done | mean E_pen %.6f -> %.6f',
                 epoch, e_before / max(n_seen, 1), e_after / max(n_seen, 1))

    final_path = ckpt_dir / 'corrector_final.pth'
    torch.save(corrector.state_dict(), final_path)
    Log.info('Saved final corrector checkpoint to %s', final_path)


if __name__ == '__main__':
    train(parse_config_from_args())
