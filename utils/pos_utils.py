import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.rigid_utils import exp_se3


def get_embedder(multires, i=1):
    if i == -1:
        return nn.Identity(), 3

    embed_kwargs = {
        'include_input': True,
        'input_dims': i,
        'max_freq_log2': multires - 1,
        'num_freqs': multires,
        'log_sampling': True,
        'periodic_fns': [torch.sin, torch.cos],
    }

    embedder_obj = Embedder(**embed_kwargs)
    embed = lambda x, eo=embedder_obj: eo.embed(x)
    return embed, embedder_obj.out_dim


class Embedder:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.create_embedding_fn()

    def create_embedding_fn(self):
        embed_fns = []
        d = self.kwargs['input_dims']
        out_dim = 0
        if self.kwargs['include_input']:
            embed_fns.append(lambda x: x)
            out_dim += d

        max_freq = self.kwargs['max_freq_log2']
        N_freqs = self.kwargs['num_freqs']

        if self.kwargs['log_sampling']:
            freq_bands = 2. ** torch.linspace(0., max_freq, steps=N_freqs)
        else:
            freq_bands = torch.linspace(2. ** 0., 2. ** max_freq, steps=N_freqs)

        for freq in freq_bands:
            for p_fn in self.kwargs['periodic_fns']:
                embed_fns.append(lambda x, p_fn=p_fn, freq=freq: p_fn(x * freq))
                out_dim += d

        self.embed_fns = embed_fns
        self.out_dim = out_dim

    def embed(self, inputs):
        return torch.cat([fn(inputs) for fn in self.embed_fns], -1)


class DeformNetwork(nn.Module):
    def __init__(self, D=8, W=256, input_ch=3, output_ch=59, multires=10, is_blender=True, is_6dof=False,
                 enable_pinn=True, wavenumber=1.0,
                 field_multires=None):
        """
        DeformNetwork with PINN for Helmholtz equation.
        
        Args:
            enable_pinn: whether to enable PINN to learn the Helmholtz field
            wavenumber: wavenumber k (the k in the Helmholtz equation)
        """
        super(DeformNetwork, self).__init__()
        self.D = D
        self.W = W
        self.input_ch = input_ch
        self.output_ch = output_ch
        self.t_multires = 6 if is_blender else 10
        self.skips = [D // 2]
        
        # PINN-related parameters
        self.enable_pinn = enable_pinn
        self.wavenumber = wavenumber  # Helmholtz wavenumber k
        self.field_multires = field_multires

        self.embed_pos_fn, pos_input_ch = get_embedder(self.t_multires, 3)
        self.embed_fn, xyz_input_ch = get_embedder(multires, 3)
        self.xyz_input_ch = xyz_input_ch  # saved for the skip connection
        self.input_ch = xyz_input_ch + pos_input_ch

        if is_blender:
           
            self.pos_out = 90

            self.posnet = nn.Sequential(
                nn.Linear(pos_input_ch, 256), nn.ReLU(inplace=True),
                nn.Linear(256, self.pos_out))

            self.linear = nn.ModuleList(
                [nn.Linear(xyz_input_ch + self.pos_out, W)] + [
                    nn.Linear(W, W) if i not in self.skips else nn.Linear(W + xyz_input_ch + self.pos_out, W)
                    for i in range(D - 1)]
            )

        else:
            self.linear = nn.ModuleList(
                [nn.Linear(self.input_ch, W)] + [
                    nn.Linear(W, W) if i not in self.skips else nn.Linear(W + self.input_ch, W)
                    for i in range(D - 1)]
            )

        self.is_blender = is_blender
        self.is_6dof = is_6dof

        if is_6dof:
            self.branch_w = nn.Linear(W, 3)
            self.branch_v = nn.Linear(W, 3)
        else:
            self.gaussian_warp = nn.Linear(W, 3)
        self.gaussian_rotation = nn.Linear(W, 4)
        self.gaussian_scaling = nn.Linear(W, 3)
        self.gaussian_signal = nn.Linear(W,3)
        self.gaussian_phase = nn.Linear(W, 3)
        
        # ============ PINN: Helmholtz field output head ============
        if self.enable_pinn:
            # Lightweight MLP output head with skip connection x_emb
            # Input: h (W) + x_emb (xyz_input_ch); the skip connection preserves high-frequency details
            if self.field_multires is not None:
                self.embed_field_fn, field_pos_ch = get_embedder(int(self.field_multires), 3)
            else:
                self.embed_field_fn, field_pos_ch = self.embed_fn, xyz_input_ch
            self.field_pos_ch = field_pos_ch
            field_input_dim = W + field_pos_ch

            self.field_head = nn.Sequential(
                nn.Linear(field_input_dim, 128),
                nn.ReLU(inplace=True),
                nn.Linear(128, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 2)  # output: [u_real, u_imag] complex field
            )

            # Mask prediction head: distinguishes air (0) vs obstacle (1)
            self.mask_head = nn.Sequential(
                nn.Linear(W, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 1),
                nn.Sigmoid()  # output [0, 1], >0.5 means obstacle
            )

        

    def forward(self, x, t, return_field=True):
        """
        Args:
            x: Gaussian point positions (N, 3)
            t: time/transmitter position (N, 3)
            return_field: whether to return the Helmholtz field and mask (used for PINN training)

        Returns:
            d_xyz: position offset
            rotation: rotation change
            scaling: scale change
            signal: signal strength
            (optional) field_complex: complex Helmholtz field (N, 1)
            (optional) mask: air/obstacle mask (N, 1)
        """
        t_emb = self.embed_pos_fn(t)
        if self.is_blender:
            t_emb = self.posnet(t_emb)  # better for D-NeRF Dataset
        x_emb = self.embed_fn(x)
        
        
        h = torch.cat([x_emb, t_emb], dim=-1)
        for i, l in enumerate(self.linear):
            h = self.linear[i](h)
            h = F.relu(h)
            if i in self.skips:
                h = torch.cat([x_emb, t_emb, h], -1)

        if self.is_6dof:
            w = self.branch_w(h)
            v = self.branch_v(h)
            theta = torch.norm(w, dim=-1, keepdim=True)
            w = w / theta + 1e-5
            v = v / theta + 1e-5
            screw_axis = torch.cat([w, v], dim=-1)
            d_xyz = exp_se3(screw_axis, theta)
        else:
            d_xyz = self.gaussian_warp(h)
        scaling = self.gaussian_scaling(h)
        rotation = self.gaussian_rotation(h)
        signal_real = self.gaussian_signal(h)
        signal_img = self.gaussian_phase(h)
        signal_complex = signal_real*torch.exp(1j*signal_img)
        signal = torch.abs(signal_complex)

        if self.enable_pinn and return_field:
            # Skip connection: connect x_emb directly to field_head to preserve high-frequency details
            h_pinn = h
            x_emb_field = self.embed_field_fn(x) if self.field_multires is not None else x_emb
            field_input = torch.cat([h_pinn, x_emb_field], dim=-1)
            field_out = self.field_head(field_input)  # (N, 2)
            u_real = field_out[:, 0:1]  # real part (N, 1)
            u_imag = field_out[:, 1:2]  # imaginary part (N, 1)
            # Note: do not use torch.complex(); return the real and imaginary parts directly to keep the gradient graph

            # Mask prediction
            mask = self.mask_head(h_pinn)  # (N, 1), 0=air, 1=obstacle
            
            return d_xyz, rotation, scaling, signal, u_real, u_imag, mask

        return d_xyz, rotation, scaling, signal, None, None, None
