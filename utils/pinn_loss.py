"""
PINN Loss for Helmholtz Equation

Helmholtz equation: ∇²u + k²u = 0  (in air / free space)
Boundary conditions (BC):
    - Dirichlet: u = u_bc (on obstacle surface)
    - Neumann: ∂u/∂n = g (optional)
    - Sommerfeld radiation condition (far field)

Author: WRF-GSplus Team
"""

import torch
import torch.nn as nn
import torch.autograd as autograd


class HelmholtzPINNLoss(nn.Module):
    """
    Physics-Informed Neural Network Loss for Helmholtz Equation.
    
    Combined with the dynamic mask from 3DGS:
    - mask ≈ 0 (air): apply PDE constraint
    - mask ≈ 1 (obstacle): apply BC constraint
    """
    
    def __init__(self, wavenumber=1.0, pde_weight=1.0, bc_weight=1.0, 
                 sommerfeld_weight=0.1, mask_threshold=0.5, boundary_band=0.1,
                 pde_air_floor=0.05, amp_target=1.0, amp_weight=0.0,
                 source_weight=0.0, source_sigma=0.25, source_amp=1.0,
                 sommerfeld_on=False, amp_one_sided=True,
                 farfield_weight=0.0, farfield_const=None):
        """
        Args:
            wavenumber: wavenumber k (k = 2π/λ, where λ is the wavelength)
            pde_weight: weight of the PDE loss
            bc_weight: weight of the boundary condition loss
            sommerfeld_weight: weight of the Sommerfeld radiation condition
            mask_threshold: mask threshold; >threshold is treated as obstacle
            boundary_band: boundary band width; uses |mask-threshold| < band as the boundary Gaussian subset
            pde_air_floor: lower bound for the air weight used by the PDE. When the mask saturates to 1, (1-mask)→0
                would multiply the Helmholtz residual to zero; applying clamp(min=pde_air_floor) to (1-mask)
                preserves a monitorable, backpropagatable PDE signal.
        """
        super().__init__()
        self.k = wavenumber
        self.k_squared = wavenumber ** 2
        self.pde_weight = pde_weight
        self.bc_weight = bc_weight
        self.sommerfeld_weight = sommerfeld_weight
        self.mask_threshold = mask_threshold
        self.boundary_band = boundary_band
        self.pde_air_floor = float(pde_air_floor)
        self.amp_target = float(amp_target)
        self.amp_weight = float(amp_weight)

        self.source_weight = float(source_weight)
        self.source_sigma = float(source_sigma)
        self.source_amp = float(source_amp)
        self.sommerfeld_on = bool(sommerfeld_on)
        self.amp_one_sided = bool(amp_one_sided)

        self.farfield_weight = float(farfield_weight)
        self.farfield_const = farfield_const
        self.sommerfeld_far_quantile = 0.7

    def source_term(self, x, source_pos):
        """Smoothed point source s(x) = A exp(-||x - t||^2 / (2 sigma^2)), shape (N, 1)."""
        t = source_pos.reshape(1, -1)[:, :x.shape[1]]
        r2 = ((x - t) ** 2).sum(dim=-1, keepdim=True)
        return self.source_amp * torch.exp(-r2 / (2.0 * self.source_sigma ** 2))
    
    def compute_laplacian(self, u, x):
        """
        Compute the Laplacian ∇²u of the scalar field u
        using automatic differentiation

        Args:
            u: field values (N, 1), real
            x: coordinates (N, 3), must have requires_grad=True

        Returns:
            laplacian: ∇²u (N, 1)
        """
        # Use the sum of u for gradient computation (handles the batch case)
        u_sum = u.sum()

        # First-order derivatives ∂u/∂x, ∂u/∂y, ∂u/∂z
        grad_u = autograd.grad(
            outputs=u_sum,
            inputs=x,
            create_graph=True,
            retain_graph=True,
            allow_unused=True
        )[0]  # (N, 3)
        
        if grad_u is None:
            # If the gradient is None, return zeros
            return torch.zeros_like(u)

        # Second-order derivatives ∂²u/∂x², ∂²u/∂y², ∂²u/∂z²
        laplacian = torch.zeros_like(u)
        for i in range(3):
            grad_u_i = grad_u[:, i]  # (N,)
            grad2_u_i = autograd.grad(
                outputs=grad_u_i.sum(),
                inputs=x,
                create_graph=True,
                retain_graph=True,
                allow_unused=True
            )[0]  # (N, 3)
            
            if grad2_u_i is not None:
                laplacian = laplacian + grad2_u_i[:, i:i+1]  # ∂²u/∂xi²
        
        return laplacian  # (N, 1)
    
    def compute_laplacian_dual(self, u_real, u_imag, x):
        """Speed-only: compute Laplacians for both real and imag channels in one go.

        Reduces autograd calls 8 -> 4 vs computing each channel separately
        (1 first-order + 3 second-order, both channels via is_grads_batched).
        Mathematically equivalent to calling compute_laplacian twice.

        Args:
            u_real, u_imag: (N, 1) field channels
            x: (N, 3) coordinates with requires_grad=True

        Returns:
            (laplacian_real, laplacian_imag), each (N, 1)
        """
        u_stack = torch.cat([u_real, u_imag], dim=-1)              # (N, 2)
        N = x.shape[0]
        eye2 = torch.eye(2, device=x.device, dtype=u_stack.dtype)  # (2, 2)
        grad_out = eye2.unsqueeze(1).expand(2, N, 2).contiguous()  # (2, N, 2)

        # First-order: J[c, n, j] = du_stack[n, c] / dx[n, j], one batched call
        J = autograd.grad(
            outputs=u_stack, inputs=x, grad_outputs=grad_out,
            create_graph=True, retain_graph=True,
            is_grads_batched=True, allow_unused=True,
        )[0]
        if J is None:
            return torch.zeros_like(u_real), torch.zeros_like(u_imag)
        grad_real, grad_imag = J[0], J[1]                          # (N, 3) each

        # Second-order: per direction i, one batched call that returns both channels
        laplacian_real = torch.zeros_like(u_real)
        laplacian_imag = torch.zeros_like(u_imag)
        for i in range(3):
            g_i_stack = torch.stack(
                [grad_real[:, i], grad_imag[:, i]], dim=-1)        # (N, 2)
            H_i = autograd.grad(
                outputs=g_i_stack, inputs=x, grad_outputs=grad_out,
                create_graph=True, retain_graph=True,
                is_grads_batched=True, allow_unused=True,
            )[0]
            if H_i is None:
                continue
            laplacian_real = laplacian_real + H_i[0, :, i:i+1]
            laplacian_imag = laplacian_imag + H_i[1, :, i:i+1]
        return laplacian_real, laplacian_imag

    def compute_gradient(self, u, x):
        """
        Compute the gradient ∇u of the field u

        Args:
            u: field values (N, 1)
            x: coordinates (N, 3)

        Returns:
            grad_u: ∇u (N, 3) or None
        """
        grad_u = autograd.grad(
            outputs=u.sum(),
            inputs=x,
            create_graph=True,
            retain_graph=True,
            allow_unused=True
        )[0]
        return grad_u
    
    def pde_loss(self, u_real, u_imag, x):
        """
        Helmholtz PDE loss: ∇²u + k²u = 0

        For a complex field, the real and imaginary parts satisfy the equation separately

        Args:
            u_real: real part of the field (N, 1)
            u_imag: imaginary part of the field (N, 1)
            x: coordinates (N, 3), must have requires_grad=True

        Returns:
            loss: PDE residual loss
        """
        # Compute the Laplacian of the real part
        laplacian_real = self.compute_laplacian(u_real, x)
        # Compute the Laplacian of the imaginary part
        laplacian_imag = self.compute_laplacian(u_imag, x)

        # Helmholtz residual: ∇²u + k²u = 0
        residual_real = laplacian_real + self.k_squared * u_real
        residual_imag = laplacian_imag + self.k_squared * u_imag

        # MSE loss
        loss = torch.mean(residual_real ** 2) + torch.mean(residual_imag ** 2)
        return loss
    
    def bc_dirichlet_loss(self, u_real, u_imag, u_bc=0.0):
        """
        Dirichlet boundary condition loss: u = u_bc (typically u_bc = 0 on the obstacle surface)

        Args:
            u_real: real part of the field (N, 1)
            u_imag: imaginary part of the field (N, 1)
            u_bc: boundary value (scalar)

        Returns:
            loss: BC residual loss
        """
        if isinstance(u_bc, (int, float)):
            u_bc_real = u_bc
            u_bc_imag = 0.0
        else:
            u_bc_real = u_bc
            u_bc_imag = 0.0
        
        loss = torch.mean((u_real - u_bc_real) ** 2) + torch.mean((u_imag - u_bc_imag) ** 2)
        return loss
    
    def sommerfeld_loss(self, u_real, u_imag, x, source_pos):
        """
        Sommerfeld radiation condition (far field):
        lim(r→∞) r(∂u/∂r - iku) = 0

        Args:
            u_real: real part of the field (N, 1)
            u_imag: imaginary part of the field (N, 1)
            x: coordinates (N, 3)
            source_pos: source position (3,)

        Returns:
            loss: Sommerfeld condition loss
        """
        # Compute the distance and direction to the source point
        r_vec = x - source_pos.unsqueeze(0)  # (N, 3)
        r = torch.norm(r_vec, dim=-1, keepdim=True) + 1e-8  # (N, 1)
        r_hat = r_vec / r  # unit radial vector (N, 3)

        # Compute the radial derivative ∂u/∂r = ∇u · r_hat
        grad_u_real = self.compute_gradient(u_real, x)  # (N, 3)
        grad_u_imag = self.compute_gradient(u_imag, x)  # (N, 3)
        
        if grad_u_real is None or grad_u_imag is None:
            return torch.tensor(0.0, device=x.device)
        
        du_dr_real = torch.sum(grad_u_real * r_hat, dim=-1, keepdim=True)  # (N, 1)
        du_dr_imag = torch.sum(grad_u_imag * r_hat, dim=-1, keepdim=True)  # (N, 1)
        
        # Sommerfeld: ∂u/∂r - iku ≈ 0
        # For u = u_r + i*u_i:
        # ∂u/∂r - iku = (∂u_r/∂r + k*u_i) + i(∂u_i/∂r - k*u_r)
        residual_real = du_dr_real + self.k * u_imag
        residual_imag = du_dr_imag - self.k * u_real

        r_cut = torch.quantile(r.detach().flatten(), self.sommerfeld_far_quantile)
        gate = (r >= r_cut).float()
        r_max = torch.clamp(r.detach().max(), min=1e-6)
        weight = gate * (r / r_max)

        denom = torch.clamp(gate.sum(), min=1.0)
        loss = torch.sum(weight * (residual_real ** 2 + residual_imag ** 2)) / denom
        return loss
    
    def forward(self, u_real, u_imag, x, mask, source_pos=None, u_bc=0.0):
        """
        Compute the total PINN loss (using soft-mask weighting, keeping the gradient graph intact)

        Args:
            u_real: real part of the Helmholtz field (N, 1)
            u_imag: imaginary part of the Helmholtz field (N, 1)
            x: coordinates (N, 3), must have requires_grad=True
            mask: air/obstacle mask (N, 1), 0=air, 1=obstacle
            source_pos: source position (3,), used for the Sommerfeld condition
            u_bc: Dirichlet boundary value

        Returns:
            total_loss: total loss
            loss_dict: dictionary of individual losses
        """
        loss_dict = {}

        # Use a soft mask: air_weight is close to 1 in air regions; add a lower bound to avoid the PDE term being identically 0 when mask→1
        raw_air = 1.0 - mask
        air_weight = raw_air.clamp(min=self.pde_air_floor)
        loss_dict['mean_raw_air_weight'] = raw_air.mean().item()
        loss_dict['mean_pde_air_weight'] = air_weight.mean().item()

        # Define the boundary using only the current subset of Gaussian points: |mask-threshold| < boundary_band
        boundary_mask = (torch.abs(mask - self.mask_threshold) < self.boundary_band).float()  # (N, 1)
        num_boundary = int(boundary_mask.sum().item())

        # In extreme cases, avoid an empty boundary causing a NaN loss: fall back to the top-k Gaussians closest to the threshold
        if num_boundary == 0:
            k = min(256, mask.shape[0])
            dist = torch.abs(mask.squeeze(-1) - self.mask_threshold)
            _, idx = torch.topk(dist, k=k, largest=False)
            boundary_mask = torch.zeros_like(mask)
            boundary_mask[idx] = 1.0
            num_boundary = k
        
        # 1. PDE loss (over the whole domain, but weighted by air_weight)
        # Laplacian of the real and imaginary parts in one batched autograd pass
        laplacian_real, laplacian_imag = self.compute_laplacian_dual(u_real, u_imag, x)

        residual_real = laplacian_real + self.k_squared * u_real
        residual_imag = laplacian_imag + self.k_squared * u_imag
        src = None
        if self.source_weight > 0 and source_pos is not None:
            src = self.source_term(x, source_pos)
            residual_real = residual_real + self.source_weight * src

        # Weighted PDE loss (high weight in air regions)
        pde_abs = torch.mean(air_weight * (residual_real ** 2 + residual_imag ** 2))
        if src is not None:
            src_ms = torch.mean(air_weight * (self.source_weight * src) ** 2)
            pde_loss = pde_abs / (src_ms + 1e-20)
            loss_dict['pde_rel_to_source'] = pde_loss.item()
            loss_dict['source_rms'] = float(torch.sqrt(torch.mean(src ** 2)).item())
            loss_dict['source_ms'] = float(src_ms.item())
            with torch.no_grad():
                _thr = 0.01 * src.max()
                _sup = (src > _thr)
                loss_dict['source_support_frac'] = float(_sup.float().mean().item())
                loss_dict['num_source_support_points'] = int(_sup.sum().item())
            loss_dict['effective_source_amp'] = float(self.source_weight * self.source_amp)
        else:
            pde_loss = pde_abs
        loss_dict['pde_loss'] = pde_loss.item()
        loss_dict['pde_loss_abs'] = pde_abs.item()

        with torch.no_grad():
            u_abs = torch.sqrt(u_real ** 2 + u_imag ** 2)
            lap_ms = (laplacian_real ** 2 + laplacian_imag ** 2).mean()
            k2u_ms = (self.k_squared ** 2) * (u_real ** 2 + u_imag ** 2).mean()
            res_ms = (residual_real ** 2 + residual_imag ** 2).mean()
            loss_dict['u_abs_mean'] = u_abs.mean().item()
            loss_dict['u_abs_rms'] = torch.sqrt((u_abs ** 2).mean()).item()
            loss_dict['u_abs_max'] = u_abs.max().item()
            loss_dict['lap_rms'] = torch.sqrt(lap_ms).item()
            loss_dict['k2u_rms'] = torch.sqrt(k2u_ms).item()
            # Relative residual: ||del^2 u + k^2 u|| / ||k^2 u||. A collapsed field leaves
            # this at O(1) (nothing cancels); a field that genuinely solves Helmholtz drives
            # it below 1 because the Laplacian cancels the k^2 u term.
            loss_dict['rel_residual'] = torch.sqrt(res_ms / (k2u_ms + 1e-30)).item()
            loss_dict['lap_over_k2u'] = torch.sqrt(lap_ms / (k2u_ms + 1e-30)).item()

        # 2. BC loss (only the boundary Gaussian subset)
        # Dirichlet BC: u = u_bc
        bc_residual_real = (u_real - u_bc) ** 2
        bc_residual_imag = (u_imag - 0.0) ** 2

        boundary_denom = torch.clamp(boundary_mask.sum(), min=1.0)
        bc_abs = torch.sum(boundary_mask * (bc_residual_real + bc_residual_imag)) / boundary_denom
        bc_loss = bc_abs
        loss_dict['bc_loss'] = bc_loss.item()
        loss_dict['bc_loss_abs'] = bc_abs.item()
        loss_dict['num_boundary_points'] = num_boundary

        if self.amp_weight > 0:
            u_ms = torch.mean(u_real ** 2 + u_imag ** 2)
            u_rms = torch.sqrt(u_ms + 1e-20)
            _lt = torch.log(torch.tensor(self.amp_target, device=u_rms.device))
            if self.amp_one_sided:
                amp_loss = torch.clamp(_lt - torch.log(u_rms + 1e-20), min=0.0) ** 2
            else:
                amp_loss = (torch.log(u_rms + 1e-20) - _lt) ** 2
            loss_dict['amp_loss'] = amp_loss.item()
            loss_dict['u_rms_over_min'] = float((u_rms / self.amp_target).item())
            loss_dict['collapsed_u'] = float(u_rms.item() < self.amp_target)
        else:
            amp_loss = torch.zeros((), device=u_real.device)
            loss_dict['amp_loss'] = 0.0

        if self.farfield_weight > 0 and source_pos is not None and self.farfield_const:
            with torch.no_grad():
                _t = source_pos.reshape(1, -1)[:, :x.shape[1]]
            _r = (x - _t).norm(dim=-1, keepdim=True).clamp(min=1e-6)
            _ur = torch.sqrt(torch.mean((u_real ** 2 + u_imag ** 2) * _r ** 2) + 1e-30)
            ff_loss = (torch.log(_ur)
                       - torch.log(torch.tensor(self.farfield_const, device=_ur.device))) ** 2
            loss_dict['farfield_loss'] = float(ff_loss.item())
            loss_dict['u_times_r_rms'] = float(_ur.item())
        else:
            ff_loss = torch.zeros((), device=u_real.device)

        if self.sommerfeld_on and source_pos is not None and self.sommerfeld_weight > 0:
            som_loss = self.sommerfeld_loss(u_real, u_imag, x, source_pos.reshape(-1)[:3])
            loss_dict['sommerfeld_loss'] = float(som_loss.item())
        else:
            som_loss = torch.zeros((), device=u_real.device)

        # 4. Total loss
        total_loss = (self.pde_weight * pde_loss + self.bc_weight * bc_loss
                      + self.amp_weight * amp_loss
                      + self.sommerfeld_weight * som_loss
                      + self.farfield_weight * ff_loss)
        if not torch.isfinite(total_loss):
            loss_dict['nonfinite_loss'] = 1.0
            total_loss = torch.zeros((), device=u_real.device, requires_grad=True)
        else:
            loss_dict['nonfinite_loss'] = 0.0
        
        loss_dict.setdefault('sommerfeld_loss', 0.0)
        loss_dict['total_pinn_loss'] = total_loss.item()
        
        return total_loss, loss_dict


class MaskRegularizationLoss(nn.Module):
    """
    Mask regularization loss, encouraging the mask to be close to 0 or 1 (binarization)
    """
    
    def __init__(self, entropy_weight=0.1, sparsity_weight=0.01,
                 balance_target=None, balance_weight=0.0):
        """
        Args:
            entropy_weight: weight of the binary-entropy term
            sparsity_weight: weight of the mean-mask (sparsity) term
            balance_target: target obstacle volume fraction rho; adds (mean(m) - rho)^2
            balance_weight: weight of the volume-fraction term
        """
        super().__init__()
        self.entropy_weight = entropy_weight
        self.sparsity_weight = sparsity_weight
        self.balance_target = balance_target
        self.balance_weight = float(balance_weight)
    
    def forward(self, mask):
        """
        Args:
            mask: (N, 1) in the range [0, 1]

        Returns:
            loss: regularization loss
        """
        # Binary entropy loss: encourages the mask to be close to 0 or 1
        # H = -p*log(p) - (1-p)*log(1-p), minimized when p=0 or p=1
        eps = 1e-7
        entropy = -mask * torch.log(mask + eps) - (1 - mask) * torch.log(1 - mask + eps)
        entropy_loss = torch.mean(entropy)

        # Sparsity loss: encourages a smaller obstacle region
        sparsity_loss = torch.mean(mask)
        
        total_loss = self.entropy_weight * entropy_loss + self.sparsity_weight * sparsity_loss
        if self.balance_target is not None and self.balance_weight > 0:
            balance_loss = (mask.mean() - self.balance_target) ** 2
            total_loss = total_loss + self.balance_weight * balance_loss
        else:
            balance_loss = torch.zeros((), device=mask.device)
        
        with torch.no_grad():
            stats = {
                'mask_mean': mask.mean().item(),
                'mask_std': mask.std().item(),
                'mask_frac_obstacle': (mask > 0.5).float().mean().item(),
                'mask_frac_confident': ((mask < 0.1) | (mask > 0.9)).float().mean().item(),
            }
        return total_loss, {
            'mask_entropy_loss': entropy_loss.item(),
            'mask_sparsity_loss': sparsity_loss.item(),
            'mask_balance_loss': float(balance_loss.item()),
            **stats,
        }
