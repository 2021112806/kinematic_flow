# ArticFlow Stage II: SDF-guided Residual Physical Rectification
# Frozen-SDF penetration energy + separately trained part-wise residual
# corrector for joint axes / joint limits (paper Sec. 2.3, Eq. 6-9).
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Optional, Tuple
from torch import Tensor


class PEBE(nn.Module):
    """Part Energy Boundary Encoder - predicts oriented quadratic SDF primitives.

    Maps a 768-dim geometric latent z_i to K oriented quadratic primitives
    {(mu_k, S_k, epsilon_k)}_{k=1..K}, forming a differentiable SDF proxy.
    """

    def __init__(self, latent_dim: int = 768, num_primitives: int = 8, hidden_dim: int = 256):
        super().__init__()
        self.num_primitives = num_primitives
        self.latent_dim = latent_dim

        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        self.mu_head = nn.Linear(hidden_dim, num_primitives * 3)
        self.scale_head = nn.Linear(hidden_dim, num_primitives * 6)
        self.eps_head = nn.Linear(hidden_dim, num_primitives)

    def forward(self, z: Tensor) -> Dict[str, Tensor]:
        """Predict primitives from latent code.

        Args:
            z: [B, latent_dim] latent codes

        Returns:
            dict with keys:
                mu:      [B, K, 3] primitive centers
                S_tril:  [B, K, 3, 3] lower-triangular scale matrices (PSD by construction)
                epsilon: [B, K] distance thresholds
        """
        B = z.shape[0]
        K = self.num_primitives
        h = self.mlp(z)

        mu = self.mu_head(h).view(B, K, 3)
        epsilon = F.softplus(self.eps_head(h).view(B, K)) + 0.01

        S_params = self.scale_head(h).view(B, K, 6)
        S_tril = torch.zeros(B, K, 3, 3, device=z.device, dtype=z.dtype)
        S_tril[:, :, 0, 0] = F.softplus(S_params[:, :, 0]) + 0.001
        S_tril[:, :, 1, 1] = F.softplus(S_params[:, :, 1]) + 0.001
        S_tril[:, :, 2, 2] = F.softplus(S_params[:, :, 2]) + 0.001
        S_tril[:, :, 1, 0] = S_params[:, :, 3]
        S_tril[:, :, 2, 0] = S_params[:, :, 4]
        S_tril[:, :, 2, 1] = S_params[:, :, 5]

        S_psd = S_tril @ S_tril.transpose(-2, -1)

        return {'mu': mu, 'S': S_psd, 'epsilon': epsilon}


def transform_primitive(mu: Tensor, S: Tensor, T_mat: Tensor) -> Tuple[Tensor, Tensor]:
    """Apply SE(3) transform T to a primitive (mu, S).

    Args:
        mu:   [..., 3] center
        S:    [..., 3, 3] scale PSD matrix
        T_mat: [4, 4] or [..., 4, 4] SE(3) transform

    Returns:
        mu_T: [..., 3] transformed center
        S_T:  [..., 3, 3] transformed scale
    """
    R = T_mat[..., :3, :3]
    t = T_mat[..., :3, 3]
    mu_T = (R @ mu.unsqueeze(-1)).squeeze(-1) + t
    S_T = R @ S @ R.transpose(-2, -1)
    return mu_T, S_T


def primitive_sdf(points: Tensor, mu: Tensor, S: Tensor, epsilon: Tensor) -> Tensor:
    """Compute SDF of a single primitive at query points.

    phi_k(p) = (p - mu)^T S (p - mu) - epsilon

    Args:
        points:  [B, N, 3] query points
        mu:      [B, 3] primitive center
        S:       [B, 3, 3] primitive scale
        epsilon: [B] threshold

    Returns:
        sdf: [B, N] signed distance
    """
    d = points - mu.unsqueeze(1)
    Sd = (S.unsqueeze(1) @ d.unsqueeze(-1)).squeeze(-1)
    quad = (d * Sd).sum(dim=-1)
    return quad - epsilon.unsqueeze(1)


def part_sdf(points: Tensor, mu: Tensor, S: Tensor, epsilon: Tensor) -> Tensor:
    """Compute SDF of a part (minimum over all primitives).

    Args:
        points:  [B, N, 3] query points
        mu:      [B, K, 3] primitive centers
        S:       [B, K, 3, 3] primitive scales
        epsilon: [B, K] thresholds

    Returns:
        sdf: [B, N] part SDF (min over primitives)
    """
    B, K, _ = mu.shape
    N = points.shape[1]
    sdf_all = []
    for k in range(K):
        sdf_k = primitive_sdf(points, mu[:, k], S[:, k], epsilon[:, k])
        sdf_all.append(sdf_k)
    sdf_all = torch.stack(sdf_all, dim=1)
    return sdf_all.min(dim=1).values


def repulsive_potential(sdf_i: Tensor, sdf_j: Tensor, tau: float = 0.05) -> Tensor:
    """Repulsive potential psi for collision detection.

    psi(p, T) = max(0, tau - phi(p, T))

    Args:
        sdf_i: [B, N] SDF of part i at points
        sdf_j: [B, N] SDF of part j at points
        tau:   distance threshold

    Returns:
        energy: [B] per-batch energy
    """
    psi_i = F.relu(tau - sdf_i)
    psi_j = F.relu(tau - sdf_j)
    return (psi_i * psi_j).mean(dim=1)


class SweptCollisionEnergy(nn.Module):
    """Swept signed-distance collision energy over articulation states.

    Computes E_phys(x) = (1/|T|) * sum_{tau in T} sum_{(i,j) in E} E_ij(tau, i, j)
    over a quadrature set of motion states (closed, open, midpoint, intermediates).
    """

    def __init__(self, tau: float = 0.05, num_contact_samples: int = 256,
                 broad_phase_radius: float = 1.0):
        super().__init__()
        self.tau = tau
        self.num_contact_samples = num_contact_samples
        self.broad_phase_radius = broad_phase_radius

    def sample_contact_points(self, mu: Tensor, S: Tensor, num_samples: int) -> Tensor:
        """Sample contact points from primitive surfaces.

        Uses Gaussian sampling around each primitive center with covariance S^{-1}.
        """
        B, K = mu.shape[0], mu.shape[1]
        device = mu.device
        samples_per_prim = max(num_samples // K, 1)
        total = samples_per_prim * K

        L = torch.linalg.cholesky(S)
        noise = torch.randn(B, K, samples_per_prim, 3, device=device, dtype=mu.dtype)
        samples = mu.unsqueeze(2) + (L.unsqueeze(2) @ noise.unsqueeze(-1)).squeeze(-1)

        samples = samples.view(B, total, 3)
        return samples[:, :num_samples]

    def broad_phase_filter(self, mu_i: Tensor, mu_j: Tensor) -> Tensor:
        """Sphere-based broad phase: return True for pairs needing fine check."""
        centers_i = mu_i.mean(dim=1)
        centers_j = mu_j.mean(dim=1)
        dist = (centers_i - centers_j).norm(dim=-1)
        return dist < self.broad_phase_radius

    def pairwise_energy(self, prim_i: Dict[str, Tensor], prim_j: Dict[str, Tensor],
                        T_i: Tensor, T_j: Tensor) -> Tensor:
        """Compute E_ij between two parts at given transform state.

        Args:
            prim_i/j: dict with 'mu', 'S', 'epsilon' from PEBE
            T_i/j:    [B, 4, 4] SE(3) transforms

        Returns:
            E_ij: [B] pairwise collision energy
        """
        B = T_i.shape[0]
        device = T_i.device

        mu_i, S_i, eps_i = prim_i['mu'], prim_i['S'], prim_i['epsilon']
        mu_j, S_j, eps_j = prim_j['mu'], prim_j['S'], prim_j['epsilon']

        mu_i_T, S_i_T = transform_primitive(mu_i, S_i, T_i)
        mu_j_T, S_j_T = transform_primitive(mu_j, S_j, T_j)

        broad_mask = self.broad_phase_filter(mu_i_T, mu_j_T)
        if not broad_mask.any():
            return torch.zeros(B, device=device)

        samples = self.sample_contact_points(mu_i_T, S_i_T, self.num_contact_samples)

        sdf_i = torch.zeros(B, self.num_contact_samples, device=device)
        sdf_j = torch.zeros(B, self.num_contact_samples, device=device)

        idx = broad_mask.nonzero(as_tuple=True)[0]
        for b in idx:
            sdf_i[b] = part_sdf(
                samples[b:b+1], mu_i_T[b:b+1], S_i_T[b:b+1], eps_i[b:b+1]
            )
            sdf_j[b] = part_sdf(
                samples[b:b+1], mu_j_T[b:b+1], S_j_T[b:b+1], eps_j[b:b+1]
            )

        energy = repulsive_potential(sdf_i, sdf_j, self.tau)
        energy[~broad_mask] = 0.0
        return energy

    def forward(self, part_primitives: List[Dict[str, Tensor]],
                transforms_per_state: List[Dict[int, Tensor]],
                parent_indices: List[int]) -> Tensor:
        """Compute total swept collision energy over articulation states.

        E_phys = (1/|T|) * sum_{tau} sum_{i,j not parent-child} E_ij(tau, i, j)

        Args:
            part_primitives: list of PEBE outputs for each part
            transforms_per_state: list of {part_idx: [B, 4, 4]} per state tau
            parent_indices: dfn_fa for each part

        Returns:
            E_phys: [B] total collision energy (scalar per batch element)
        """
        n_states = len(transforms_per_state)
        n_parts = len(part_primitives)
        B = list(transforms_per_state[0].values())[0].shape[0]
        device = list(transforms_per_state[0].values())[0].device

        non_adjacent_pairs = []
        for i in range(n_parts):
            for j in range(i + 1, n_parts):
                if parent_indices[i] != j and parent_indices[j] != i:
                    non_adjacent_pairs.append((i, j))

        if not non_adjacent_pairs:
            return torch.zeros(B, device=device, requires_grad=True)

        total_E = torch.zeros(B, device=device)
        for transforms in transforms_per_state:
            for i, j in non_adjacent_pairs:
                if i in transforms and j in transforms:
                    T_i = transforms[i]
                    T_j = transforms[j]
                    E_ij = self.pairwise_energy(
                        part_primitives[i], part_primitives[j], T_i, T_j
                    )
                    total_E = total_E + E_ij

        return total_E / (n_states * max(len(non_adjacent_pairs), 1))


class DifferentiableArticulation(nn.Module):
    """Differentiable forward kinematics for Stage II gradient cues.

    Mirrors utils.por_cuda.get_trans_matrix in autograd-friendly float32:
    each part transform at ratio r is
        M(r) = Rot(origin, axis, r_min + r*(r_max - r_min))
             @ Trans(axis, p_min + r*(p_max - p_min))
    with limits laid out as [p_min, p_max, r_min, r_max].
    """

    def forward(self, parent_pos: List[int], axes: Tensor, limits: Tensor,
                origins: Tensor, ratios: Tensor) -> List[Dict[int, Tensor]]:
        """Build per-state SE(3) transforms.

        Args:
            parent_pos: [N] position of each part's parent within the node
                list, or -1 when the parent is not part of the list (e.g. the
                dropped root token), in which case no composition is applied.
                Node order must be topological (parents before children).
            axes:   [N, 3] joint axes (differentiable).
            limits: [N, 4] joint limits [p_min, p_max, r_min, r_max] (differentiable).
            origins: [N, 3] joint origins (constant).
            ratios: [S] articulation-state sampling ratios in [0, 1].

        Returns:
            list of {part position: [4, 4]} per state, composed with parent transforms.
        """
        n_parts = axes.shape[0]

        transforms_per_state = []
        for ratio in ratios:
            M_dict = {i: self._part_transform(axes[i], limits[i], origins[i], ratio)
                      for i in range(n_parts)}
            for i in range(n_parts):
                fa = parent_pos[i]
                if fa >= 0:
                    M_dict[i] = M_dict[i] @ M_dict[fa]
            transforms_per_state.append(M_dict)
        return transforms_per_state

    @staticmethod
    def _part_transform(axis: Tensor, limit: Tensor, origin: Tensor, ratio: Tensor) -> Tensor:
        device, dtype = axis.device, axis.dtype
        distance = limit[0] + (limit[1] - limit[0]) * ratio
        angle = limit[2] + (limit[3] - limit[2]) * ratio

        Mt = torch.eye(4, device=device, dtype=dtype)
        Mt[:3, 3] = axis * distance

        d = axis / axis.norm(p=2).clamp_min(1e-12)
        K = torch.stack([
            torch.stack([d.new_zeros(()), -d[2], d[1]]),
            torch.stack([d[2], d.new_zeros(()), -d[0]]),
            torch.stack([-d[1], d[0], d.new_zeros(())]),
        ])
        R = torch.eye(3, device=device, dtype=dtype) \
            + torch.sin(angle) * K + (1 - torch.cos(angle)) * (K @ K)

        Mr = torch.eye(4, device=device, dtype=dtype)
        Mr[:3, :3] = R
        T = torch.eye(4, device=device, dtype=dtype)
        T[:3, 3] = -origin
        T_inv = torch.eye(4, device=device, dtype=dtype)
        T_inv[:3, 3] = origin
        return T_inv @ Mr @ T @ Mt


def sample_surface_points(mu: Tensor, S: Tensor, num_samples: int) -> Tensor:
    """Sample points around primitive surfaces (mu [K,3], S [K,3,3])."""
    K = mu.shape[0]
    per_prim = max(num_samples // K, 1)
    L = torch.linalg.cholesky(S)
    noise = torch.randn(K, per_prim, 3, device=mu.device, dtype=mu.dtype)
    pts = mu.unsqueeze(1) + (L.unsqueeze(1) @ noise.unsqueeze(-1)).squeeze(-1)
    return pts.reshape(-1, 3)[:num_samples]


def penetration_energy(primitives: List[Dict[str, Tensor]],
                       transforms_per_state: List[Dict[int, Tensor]],
                       parent_pos: List[int],
                       num_samples: int = 256) -> Tensor:
    """Swept penetration energy E_pen(y) (paper Eq. 6).

    For every sampled articulation state and every unordered non-adjacent
    part pair (i, j), samples surface points of each part and averages the
    truncated signed distance [-phi]_+ of the other part's frozen SDF.

    Args:
        primitives: list of PEBE outputs ('mu' [1,K,3], 'S' [1,K,3,3],
            'epsilon' [1,K]) per part.
        transforms_per_state: list of {part position: [4, 4]} SE(3) transforms.
        parent_pos: [N] parent position per part (-1 = parent not in the list);
            parent-child pairs are excluded from evaluation.
        num_samples: surface points sampled per part and state.

    Returns:
        Scalar E_pen, differentiable w.r.t. the transforms.
    """
    n_parts = len(primitives)
    pair_energies = []
    for transforms in transforms_per_state:
        for i in range(n_parts):
            for j in range(i + 1, n_parts):
                if parent_pos[i] == j or parent_pos[j] == i:
                    continue
                pair_energies.append(
                    _pair_penetration(primitives[i], primitives[j],
                                      transforms[i], transforms[j], num_samples)
                )
    if not pair_energies:
        return torch.zeros((), device=primitives[0]['mu'].device)
    return torch.stack(pair_energies).mean()


def _pair_penetration(prim_i: Dict[str, Tensor], prim_j: Dict[str, Tensor],
                      T_i: Tensor, T_j: Tensor, num_samples: int) -> Tensor:
    """Average [-phi]_+ between two parts at one articulation state, both directions."""
    mu_i, S_i = transform_primitive(prim_i['mu'][0], prim_i['S'][0], T_i)
    mu_j, S_j = transform_primitive(prim_j['mu'][0], prim_j['S'][0], T_j)

    pts_i = sample_surface_points(mu_i, S_i, num_samples)
    phi_j = part_sdf(pts_i.unsqueeze(0), mu_j.unsqueeze(0), S_j.unsqueeze(0),
                     prim_j['epsilon'][0].unsqueeze(0))
    pen_ij = F.relu(-phi_j).mean()

    pts_j = sample_surface_points(mu_j, S_j, num_samples)
    phi_i = part_sdf(pts_j.unsqueeze(0), mu_i.unsqueeze(0), S_i.unsqueeze(0),
                     prim_i['epsilon'][0].unsqueeze(0))
    pen_ji = F.relu(-phi_i).mean()

    return (pen_ij + pen_ji) / 2


def compute_primitives(pebe: PEBE, zs: List[Tensor]) -> List[Dict[str, Tensor]]:
    """Run the frozen PEBE on per-part latent codes.

    Args:
        pebe: frozen PEBE module.
        zs: list of [768] or [1, 768] latent codes (one per part).

    Returns:
        list of {'mu': [1,K,3], 'S': [1,K,3,3], 'epsilon': [1,K]} per part.
    """
    pebe.eval()
    primitives = []
    for z in zs:
        z = z.reshape(1, -1)
        with torch.no_grad():
            prim = pebe(z)
        primitives.append({k: v for k, v in prim.items()})
    return primitives


def penetration_energy_and_grad(primitives: List[Dict[str, Tensor]],
                                parent_pos: List[int], axes: Tensor,
                                limits: Tensor, origins: Tensor,
                                n_states: int = 5, num_samples: int = 256
                                ) -> Tuple[Tensor, Tensor, Tensor]:
    """Collision-aware response r_col(y) = [E_pen, grad_y E_pen] (paper Eq. 6-7).

    The energy and its gradient are detached, so the corrector can be trained
    without second-order derivatives.

    Returns:
        (E_pen detached [()], grad w.r.t. axes [N,3] detached,
         grad w.r.t. limits [N,4] detached), all on axes.device.
    """
    device = axes.device
    axes = axes.detach().to(device).requires_grad_(True)
    limits = limits.detach().to(device).requires_grad_(True)
    ratios = torch.linspace(0.0, 1.0, n_states, device=device)

    fk = DifferentiableArticulation()
    transforms_per_state = fk(parent_pos, axes, limits, origins.to(device), ratios)
    E = penetration_energy(primitives, transforms_per_state, parent_pos, num_samples)

    if E.requires_grad:
        g_axes, g_limits = torch.autograd.grad(E, [axes, limits], allow_unused=True)
        g_axes = g_axes if g_axes is not None else torch.zeros_like(axes)
        g_limits = g_limits if g_limits is not None else torch.zeros_like(limits)
    else:
        g_axes = torch.zeros_like(axes)
        g_limits = torch.zeros_like(limits)
    return E.detach(), g_axes.detach(), g_limits.detach()


class ResidualCorrector(nn.Module):
    """SDF-guided residual corrector R_psi (paper Eq. 8).

    A shared part-wise MLP maps per-part features
        [a_i (3), l_i (4), grad_{a_i} E (3), grad_{l_i} E (4), E (1)] = 15 dims
    to a residual update [Delta a_i (3), Delta l_i (4)]. After correction the
    joint axes are re-normalized and the joint limits are projected back to
    their valid ranges; part geometry is never modified.
    """

    def __init__(self, hidden_dim: int = 256, prismatic_bound: float = 0.5,
                 revolute_bound: float = math.pi):
        super().__init__()
        self.prismatic_bound = prismatic_bound
        self.revolute_bound = revolute_bound
        self.net = nn.Sequential(
            nn.Linear(15, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 7),
        )

    def forward(self, axes: Tensor, limits: Tensor, grad_axes: Tensor,
                grad_limits: Tensor, energy: Tensor) -> Tuple[Tensor, Tensor]:
        n_parts = axes.shape[0]
        e = energy.reshape(1).expand(n_parts, 1)
        x = torch.cat([axes, limits, grad_axes, grad_limits, e], dim=-1)
        delta = self.net(x)
        return delta[:, :3], delta[:, 3:]

    def correct(self, axes: Tensor, limits: Tensor, grad_axes: Tensor,
                grad_limits: Tensor, energy: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """y' = y + Delta y with axis renormalization and limit projection (Eq. 8)."""
        d_axes, d_limits = self.forward(axes, limits, grad_axes, grad_limits, energy)
        axes_new = axes + d_axes
        axes_new = axes_new / axes_new.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        limits_new = self._project_limits(limits + d_limits)
        return axes_new, limits_new, d_axes, d_limits

    def _project_limits(self, limits: Tensor) -> Tensor:
        p = limits[:, :2].clamp(-self.prismatic_bound, self.prismatic_bound)
        r = limits[:, 2:].clamp(-self.revolute_bound, self.revolute_bound)
        p = torch.stack([torch.minimum(p[:, 0], p[:, 1]),
                         torch.maximum(p[:, 0], p[:, 1])], dim=-1)
        r = torch.stack([torch.minimum(r[:, 0], r[:, 1]),
                         torch.maximum(r[:, 0], r[:, 1])], dim=-1)
        return torch.cat([p, r], dim=-1)


def rectification_loss(E_corrected: Tensor, d_axes: Tensor, d_limits: Tensor,
                       alpha: float) -> Tensor:
    """L_rect = E_pen(y') + alpha * ||Delta y||_2^2 (paper Eq. 9)."""
    return E_corrected + alpha * (d_axes.pow(2).sum() + d_limits.pow(2).sum())


def articulation_state_from_nodes(nodes: List[dict]) -> Tuple[Tensor, Tensor, Tensor, List[int]]:
    """Pack the rectifiable articulation state y = {a_i, l_i} from processed nodes.

    Returns:
        (axes [N,3], limits [N,4], origins [N,3], parent_pos [N]) where
        parent_pos maps each part to its parent's position in the node list
        (-1 when the parent is not in the list, e.g. the dropped root token).
    """
    axes = torch.tensor([n['joint_data_direction'] for n in nodes], dtype=torch.float32)
    limits = torch.tensor([n['limit'] for n in nodes], dtype=torch.float32)
    origins = torch.tensor([n['joint_data_origin'] for n in nodes], dtype=torch.float32)
    dfns = [int(n.get('dfn', i)) for i, n in enumerate(nodes)]
    pos_of_dfn = {d: i for i, d in enumerate(dfns)}
    parent_pos = [pos_of_dfn.get(int(n.get('dfn_fa', 0)), -1) for n in nodes]
    return axes, limits, origins, parent_pos


def apply_corrected_state(nodes: List[dict], axes_new: Tensor,
                          limits_new: Tensor) -> List[dict]:
    """Write corrected joint axes / limits back into processed node dicts."""
    axes_list = axes_new.detach().cpu().tolist()
    limits_list = limits_new.detach().cpu().tolist()
    for node, axis, limit in zip(nodes, axes_list, limits_list):
        node['joint_data_direction'] = axis
        node['limit'] = limit
    return nodes


@torch.no_grad()
def rectify_nodes(corrector: ResidualCorrector, pebe: PEBE, nodes: List[dict],
                  device: torch.device, n_states: int = 5,
                  num_samples: int = 256) -> List[dict]:
    """Stage II entry point: rectify the articulation state of generated nodes.

    Computes the collision-aware response with the frozen SDF, applies the
    trained residual corrector, and writes the corrected joint axes / limits
    back into the nodes. Part geometry (latent codes, meshes) is unchanged.
    """
    axes, limits, origins, parent_pos = articulation_state_from_nodes(nodes)
    axes, limits, origins = axes.to(device), limits.to(device), origins.to(device)
    primitives = compute_primitives(pebe, [n['z'].to(device) for n in nodes])
    E, g_axes, g_limits = penetration_energy_and_grad(
        primitives, parent_pos, axes, limits, origins,
        n_states=n_states, num_samples=num_samples,
    )
    axes_new, limits_new, _, _ = corrector.correct(axes, limits, g_axes, g_limits, E)
    return apply_corrected_state(nodes, axes_new, limits_new)
