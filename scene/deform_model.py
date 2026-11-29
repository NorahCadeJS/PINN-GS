import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.pos_utils import DeformNetwork
import os
from utils.system_utils import searchForMaxIteration
from utils.general_utils import get_expon_lr_func


class DeformModel:
    def __init__(self, is_blender=True, is_6dof=False, enable_pinn=False, wavenumber=1.0,
                 field_multires=None):
        """
        Args:
            enable_pinn: whether to enable PINN learning of the Helmholtz field
            wavenumber: the wavenumber k of the Helmholtz equation
            field_multires: positional-encoding frequencies of the field head (None = backbone encoder)
        """
        self.deform = DeformNetwork(
            is_blender=is_blender, 
            is_6dof=is_6dof,
            enable_pinn=enable_pinn,
            wavenumber=wavenumber,
            field_multires=field_multires
        ).cuda()
        self.optimizer = None
        self.pinn_optimizer = None  # separate optimizer for the PINN head
        self.spatial_lr_scale = 5
        self.enable_pinn = enable_pinn

    def step(self, xyz, time_emb, return_field=True):
        """
        Args:
            xyz: Gaussian point positions
            time_emb: time / transmitter position
            return_field: whether to return the Helmholtz field and mask
        """
        return self.deform(xyz, time_emb, return_field=return_field)

    def train_setting(self, training_args):
        # collect the parameter ids of the PINN head, to exclude them from the main optimizer
        pinn_param_ids = set()
        if self.enable_pinn:
            for p in self.deform.field_head.parameters():
                pinn_param_ids.add(id(p))
            for p in self.deform.mask_head.parameters():
                pinn_param_ids.add(id(p))
        
        # main optimizer: includes only non-PINN parameters (backbone + warp/rotation/scaling/signal heads)
        backbone_params = [p for p in self.deform.parameters() if id(p) not in pinn_param_ids]
        l = [
            {'params': backbone_params,
             'lr': training_args.position_lr_init * self.spatial_lr_scale,
             "name": "deform"}
        ]
        self.optimizer = torch.optim.Adam(l, eps=1e-15)

        self.deform_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init * self.spatial_lr_scale,
                                                       lr_final=training_args.position_lr_final,
                                                       lr_delay_mult=training_args.position_lr_delay_mult,
                                                       max_steps=training_args.deform_lr_max_steps)
        
        # PINN optimizer: field_head + mask_head, with a separate learning rate
        if self.enable_pinn:
            pinn_lr = getattr(training_args, 'pinn_lr', 1e-3)
            self.pinn_optimizer = torch.optim.Adam([
                {'params': list(self.deform.field_head.parameters()), 'lr': pinn_lr, "name": "field_head"},
                {'params': list(self.deform.mask_head.parameters()), 'lr': pinn_lr, "name": "mask_head"},
            ], eps=1e-15)
            # PINN scheduler: counts from pinn_start_iter, with independent decay
            self.pinn_scheduler_args = get_expon_lr_func(
                lr_init=pinn_lr,
                lr_final=pinn_lr * 0.01,  # decay to 1% of the initial value
                lr_delay_mult=0.01,
                max_steps=training_args.deform_lr_max_steps
            )

    def save_weights(self, model_path, iteration):
        out_weights_path = os.path.join(model_path, "deform/iteration_{}".format(iteration))
        os.makedirs(out_weights_path, exist_ok=True)
        torch.save(self.deform.state_dict(), os.path.join(out_weights_path, 'deform.pth'))

    def load_weights(self, model_path, iteration=-1):
        if iteration == -1:
            loaded_iter = searchForMaxIteration(os.path.join(model_path, "deform"))
        else:
            loaded_iter = iteration
        weights_path = os.path.join(model_path, "deform/iteration_{}/deform.pth".format(loaded_iter))
        self.deform.load_state_dict(torch.load(weights_path))

    def update_learning_rate(self, iteration):
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "deform":
                lr = self.deform_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def update_pinn_learning_rate(self, iteration, pinn_start_iter):
        """
        Update the learning rate of the PINN optimizer.
        Counts independently starting from pinn_start_iter, ensuring the PINN head has a full learning-rate decay cycle.
        """
        if self.pinn_optimizer is None:
            return
        pinn_iter = max(0, iteration - pinn_start_iter)
        lr = self.pinn_scheduler_args(pinn_iter)
        for param_group in self.pinn_optimizer.param_groups:
            param_group['lr'] = lr
        return lr
