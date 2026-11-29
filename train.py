#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import datetime
import os
import torch
import numpy as np
from random import randint
from utils.loss_utils import l2_loss, ssim as torch_ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel, DeformModel
from utils.general_utils import safe_state, get_expon_lr_func
from utils.generate_camera import generate_new_cam

from tqdm import tqdm
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
import glob
import re
import json
import time
import random

def save_model_weight(gaussians, deform, iteration, datadir, max_files=10):
    """
    Save model weights to the model_weight folder.

    Args:
        gaussians: GaussianModel instance
        deform: DeformModel instance
        iteration: current iteration number
        datadir: dataset directory path (e.g., data/room1/BLE-2.4G/)
        max_files: maximum number of saved files; delete the oldest when exceeded
    """
    import glob
    import re

    # Extract the dataset name from datadir (e.g., room1/BLE-2.4G)
    # Strip leading prefixes such as data/ or ./data/
    datadir_clean = datadir.rstrip('/')
    parts = datadir_clean.split('/')

    # Use the part after 'data' as the dataset name
    try:
        data_idx = parts.index('data')
        dataset_name = '/'.join(parts[data_idx + 1:])
    except ValueError:
        # If there is no data directory, use the last two directory levels
        dataset_name = '/'.join(parts[-2:]) if len(parts) >= 2 else parts[-1]

    # Create the save directory
    save_dir = os.path.join('model_weight', dataset_name)
    os.makedirs(save_dir, exist_ok=True)

    # Save the model
    save_path = os.path.join(save_dir, f'{iteration}.pth')
    torch.save({
        'iteration': iteration,
        'gaussians': gaussians.capture(),
        'deform': deform.deform.state_dict() if hasattr(deform, 'deform') else None,
    }, save_path)
    print(f"[ITER {iteration}] Model saved to {save_path}")
    
    # Check the file count; delete the oldest when it exceeds max_files
    existing_files = glob.glob(os.path.join(save_dir, '*.pth'))
    if len(existing_files) > max_files:
        # Sort by iteration number
        def get_iteration(filepath):
            basename = os.path.basename(filepath)
            match = re.match(r'(\d+)\.pth', basename)
            return int(match.group(1)) if match else 0
        
        existing_files.sort(key=get_iteration)
        
        # Delete the oldest files
        files_to_delete = existing_files[:len(existing_files) - max_files]
        for f in files_to_delete:
            os.remove(f)
            print(f"[Cleanup] Deleted old checkpoint: {f}")
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except ImportError:
    FUSED_SSIM_AVAILABLE = False

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False
from utils.logger import logger_config 
from scipy.spatial.transform import Rotation
from utils.data_painter import paint_spectrum_compare 
from skimage.metrics import structural_similarity as skimage_ssim
from utils.pinn_loss import HelmholtzPINNLoss, MaskRegularizationLoss
from scene.dataloader import amplitude2rssi


def quat_to_rotation_matrix(gateway_orientation):
    """
    Convert the quaternion gateway_orientation into a 3x3 rotation matrix, handling the batch dimension automatically.
    Supported shapes:
      - (4,)
      - (1, 4)
      - (N, 4) -> take only the first
    """
    if isinstance(gateway_orientation, torch.Tensor):
        go_np = gateway_orientation.detach().cpu().numpy()
    else:
        go_np = np.asarray(gateway_orientation)

    R_np = Rotation.from_quat(go_np).as_matrix()
    # R_np may be (3,3) or (N,3,3); take only the first here
    if R_np.ndim == 3:
        R_np = R_np[0]
    return torch.from_numpy(R_np).float()

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, dataset_type='rfid', rb=None):
    enable_pinn = True
    if not SPARSE_ADAM_AVAILABLE and opt.optimizer_type == "sparse_adam":
        sys.exit(f"Trying to use sparse adam but it is not installed, please install the correct rasterizer using pip install [3dgs_accel].")

    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    _tag = getattr(rb, 'tag', None) if rb is not None else None
    _suffix = f"_{_tag}" if _tag else ""
    logdir = os.path.join('logs', f"{current_time}{_suffix}_{os.getpid()}")
    log_filename = "logger.log"
    devices = torch.device('cuda')
    log_savepath = os.path.join(logdir, log_filename)
    os.makedirs(logdir,exist_ok=True)
    logger = logger_config(log_savepath=log_savepath, logging_name='gsss')
    
    logger.info("datadir:%s, logdir:%s", dataset.datadir, logdir)
    logger.info("PINN enabled: %s", enable_pinn)

    class _RBDefaults:
        pinn_weight = None; pinn_weight_final = None; pinn_warmup_iters = None
        pinn_start_iter = None; pinn_decay_start_iter = None; pinn_decay_end_iter = None
        pinn_subsample_n = None; wavenumber = None; boundary_band = None
        pde_air_floor = None; seed = 0; tag = None
        results_json = None; dump_field = False
    if rb is None:
        rb = _RBDefaults()
    eval_split = getattr(rb, 'eval_split', 'validation')
    if eval_split == 'test' and checkpoint:
        raise ValueError('Official testing requires a fresh fit on the official training IDs.')
    if eval_split == 'test' and set(testing_iterations) != {opt.iterations}:
        raise ValueError("Official test evaluation requires the final, locked iteration.")
    run_meta = {
        'eval_split': eval_split, 'iterations': opt.iterations,
        'tag': getattr(rb, 'tag', None), 'seed': getattr(rb, 'seed', 0),
        'datadir': dataset.datadir, 'dataset_type': dataset_type,
        'enable_pinn': bool(enable_pinn),
        'logdir': logdir, 'started': current_time,
    }
    run_t0 = time.time()
    phase_timing = {'pre_pinn': {'iters': 0, 'sec': 0.0}, 'pinn_active': {'iters': 0, 'sec': 0.0}}
    pinn_scale = None
    data_loss_ema = None
    pinn_steps_done = 0
    pinn_target_ratio = float(getattr(rb, 'pinn_target_ratio', 1.0))
    pinn_rescale_every = int(getattr(rb, 'pinn_rescale_every', 5000))
    collapse_monitor = {'checks': [], 'n_checks': 0, 'n_violations': 0,
                        'worst': None, 'criteria': {
                            'u_rms_min': 1e-3,
                            'mask_std_min': 1e-3,
                            'pde_rel_max': 0.95,
                            'u_rms_min_rel': 0.5,
                            'u_rms_frac_of_start': 0.2,
                        }}
    
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset, os.path.basename(logdir))
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    gaussians.gaussian_init(num_points=opt.init_num_points)
    
    # ============ PINN configuration ============
    # Densification is the only place that changes the Gaussian count (densify_and_prune runs
    # while iteration < densify_until_iter). After densify_until_iter the count is fixed, which
    # is when the PINN regularizer engages on a stable set of Gaussians.
    if enable_pinn:
        wavenumber = 1.0  # k=1 -> Helmholtz residual (del^2 u + u = 0) stays O(1); large k blows up the loss
        pinn_weight = 0.03  # peak PINN weight
        boundary_band = 0.1  # Dirichlet BC is evaluated only on the Gaussian subset with |mask - 0.5| < band
        pde_air_floor = 0.05

        if dataset_type == 'ble':
            pinn_start_iter       = 75_000   # backbone trains solo for 25k iter past densify_until
            pinn_warmup_iters     = 10_000   # short linear ramp from 0 to the peak weight
            pinn_decay_start_iter = 85_000   # decay starts immediately after warmup ends (no plateau)
            pinn_decay_end_iter   = 200_000  # decay ends at the final iteration
            pinn_weight_final     = 0.003    # floor weight (peak 0.03 -> floor 0.003; both nonzero)
            # Opacity-weighted subsampling of the Gaussian set for PINN's second-order autograd
            # (speed). The PINN loss's internal mask weighting (PDE air_weight, BC boundary mask)
            # handles physical-role partitioning after sampling. None disables subsampling.
            pinn_subsample_n      = 1500
        else:
            # RFID: start right after densification, long warmup, constant weight.
            pinn_warmup_iters     = 20_000
            pinn_start_iter       = opt.densify_until_iter + 1
            pinn_decay_start_iter = float('inf')
            pinn_decay_end_iter   = float('inf')
            pinn_weight_final     = pinn_weight   # constant peak weight after warmup (no decay)
            pinn_subsample_n      = None          # RFID uses the full Gaussian set for PINN

        for _name in ('pinn_weight', 'pinn_weight_final', 'pinn_warmup_iters',
                      'pinn_start_iter', 'pinn_decay_start_iter', 'pinn_decay_end_iter',
                      'pinn_subsample_n', 'wavenumber', 'boundary_band', 'pde_air_floor'):
            _v = getattr(rb, _name, None)
            if _v is not None:
                logger.info("rb override: %s = %s", _name, _v)
        if getattr(rb, 'pinn_weight', None) is not None:       pinn_weight = rb.pinn_weight
        if getattr(rb, 'pinn_weight_final', None) is not None: pinn_weight_final = rb.pinn_weight_final
        if getattr(rb, 'pinn_warmup_iters', None) is not None: pinn_warmup_iters = rb.pinn_warmup_iters
        if getattr(rb, 'pinn_start_iter', None) is not None:   pinn_start_iter = rb.pinn_start_iter
        if getattr(rb, 'pinn_decay_start_iter', None) is not None: pinn_decay_start_iter = rb.pinn_decay_start_iter
        if getattr(rb, 'pinn_decay_end_iter', None) is not None:   pinn_decay_end_iter = rb.pinn_decay_end_iter
        if getattr(rb, 'wavenumber', None) is not None:        wavenumber = rb.wavenumber
        if getattr(rb, 'boundary_band', None) is not None:     boundary_band = rb.boundary_band
        if getattr(rb, 'pde_air_floor', None) is not None:     pde_air_floor = rb.pde_air_floor
        # pinn_subsample_n: -1 on the CLI means "disable subsampling" (None internally).
        _sub = getattr(rb, 'pinn_subsample_n', None)
        if _sub is not None:
            pinn_subsample_n = None if _sub < 0 else int(_sub)

        # The training loop starts at iteration one. Zero requests immediate activation.
        pinn_start_iter = max(1, pinn_start_iter)

        pde_w, bc_w = 1.0, 1.0
        mask_entropy_w, mask_sparsity_w = 0.1, 0.01
        logger.info("PINN component weights: pde=%.4f, bc=%.4f, mask_entropy=%.4f, mask_sparsity=%.4f",
                    pde_w, bc_w, mask_entropy_w, mask_sparsity_w)
        pinn_loss_fn = HelmholtzPINNLoss(
            wavenumber=wavenumber,
            pde_weight=pde_w,
            bc_weight=bc_w,
            sommerfeld_weight=0.1,
            mask_threshold=0.5,
            boundary_band=boundary_band,
            pde_air_floor=pde_air_floor,
            amp_target=float(getattr(rb, 'amp_target', 1.0)),
            amp_weight=float(getattr(rb, 'amp_weight', 0.0)),
            source_weight=(0.0 if getattr(rb, 'farfield_mode', False)
                           else float(getattr(rb, 'source_weight', 0.0))),
            farfield_weight=(float(getattr(rb, 'farfield_weight', 1.0))
                             if getattr(rb, 'farfield_mode', False) else 0.0),
            source_sigma=0.25,   # replaced by lambda_eff / 3 once the wavenumber is set
            sommerfeld_on=bool(getattr(rb, 'sommerfeld_on', False)),
        )
        pinn_loss_fn.sommerfeld_weight = float(
            getattr(rb, 'sommerfeld_weight', 0.05)
            if not getattr(rb, 'farfield_mode', False) else 1.0)
        if getattr(rb, 'farfield_mode', False):
            logger.info("Far-field mode: source term off, RMS(|u| r) = C anchor, Sommerfeld weight 1.0")
        if float(getattr(rb, 'source_weight', 0.0)) > 0:
            logger.info("Inhomogeneous Helmholtz source term, weight=%.3g "
                        "(u == 0 gives L_PDE = 1)",
                        rb.source_weight)
        if bool(getattr(rb, 'sommerfeld_on', False)):
            logger.info("Sommerfeld radiation condition on, weight=%.3g", pinn_loss_fn.sommerfeld_weight)
        mask_reg_loss_fn = MaskRegularizationLoss(
            entropy_weight=mask_entropy_w, sparsity_weight=mask_sparsity_w,
            balance_target=getattr(rb, 'mask_balance_target', None),
            balance_weight=float(getattr(rb, 'mask_balance_weight', 0.0)))
        if float(getattr(rb, 'amp_weight', 0.0)) > 0:
            logger.info("Field amplitude floor: target RMS|u|=%.3g weight=%.3g",
                        getattr(rb, 'amp_target', 1.0), getattr(rb, 'amp_weight', 0.0))
        if getattr(rb, 'mask_balance_target', None) is not None:
            logger.info("Mask volume fraction: rho=%.3f weight=%.3g",
                        rb.mask_balance_target, getattr(rb, 'mask_balance_weight', 0.0))
        logger.info(
            "PINN will start after iter %d (densify_until_iter=%d), warmup_iters=%d",
            pinn_start_iter, opt.densify_until_iter, pinn_warmup_iters
        )
        if dataset_type == 'ble':
            logger.info(
                "PINN decay (BLE): %.4f -> %.4f over iter %d..%d",
                pinn_weight, pinn_weight_final, pinn_decay_start_iter, pinn_decay_end_iter
            )
            if pinn_subsample_n is not None:
                logger.info(
                    "PINN subsample (BLE): n=%d, opacity-weighted multinomial",
                    pinn_subsample_n
                )
    else:
        wavenumber = None
        pinn_weight = 0.0
        pinn_warmup_iters = 0
        pinn_start_iter = float('inf')
        pinn_decay_start_iter = float('inf')
        pinn_decay_end_iter = float('inf')
        pinn_weight_final = 0.0
        pinn_subsample_n = None

    if enable_pinn:
        logger.info("PINN schedule: warmup→plateau joint training (no freeze). start=%d, warmup=%d, peak=plateau=%.4f, final=%.4f",
                    pinn_start_iter, pinn_warmup_iters, pinn_weight, pinn_weight_final)
    
    deform = DeformModel(enable_pinn=enable_pinn, wavenumber=wavenumber,
                         field_multires=getattr(rb, 'field_multires', None))
    deform.train_setting(opt)
    
    # Initialize PINN loss
    
    
    ble_batch_size = getattr(opt, 'ble_batch_size', 1)
    scene = Scene(dataset, gaussians, dataset_type=dataset_type,
                  ble_batch_size=ble_batch_size,
                  eval_split=eval_split)
    scene.dataset_init()
    run_meta['n_train_samples'] = len(scene.train_set)
    run_meta[f'n_{eval_split}_samples'] = len(scene.test_set)
    logger.info("train samples=%d, %s samples=%d",
                len(scene.train_set), eval_split, len(scene.test_set))
    run_meta['deform_params'] = sum(pp.numel() for pp in deform.deform.parameters())
    run_meta['deform_params_pinn_heads'] = (
        sum(pp.numel() for pp in deform.deform.field_head.parameters())
        + sum(pp.numel() for pp in deform.deform.mask_head.parameters())
        if enable_pinn else 0)
    
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE 
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)

    def _benchmark_inference(n_warmup=20, n_trials=200):
        """Per-sample inference latency of the deployed model.

        The physics heads are training-time only, so the timed path is the deform
        forward + rasterize + reduce sequence used by the evaluation loop.
        """
        if scene.dataset_type != 'ble':
            return None
        with torch.no_grad():
            sample_in = scene.train_set.inputs[0:1].cuda()
            tx_e = sample_in[:, :3]
            gw_e = sample_in[0, 3:6].detach().cpu()
            cam_e = generate_new_cam(torch.eye(3).float(), gw_e,
                                     resolution=(36, 9), dataset_type='ble')
            N_e = gaussians.get_xyz.shape[0]
            xyz_e = gaussians.get_xyz.detach()
            t_in = tx_e.expand(N_e, -1)

            def _one():
                dx, dr, ds, dsig, *_ = deform.step(xyz_e, t_in, return_field=False)
                im = render(cam_e, gaussians, pipe, bg, dx, dr, ds, dsig,
                            clamp_output=False)["render"]
                return torch.abs(torch.mean(im[0] + 1j * im[1], dim=(-1, -2)))

            for _ in range(n_warmup):
                _one()
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(n_trials):
                _one()
            torch.cuda.synchronize()
            ms = (time.time() - t0) / n_trials * 1000.0
        return {'inference_ms_per_sample': ms, 'n_gaussians': int(N_e),
                'trials': n_trials}

    def _dump_physics_field(out_path, n_tx=8):
        """Dump the learned wave field and mask at every Gaussian centre, for several Tx.

        Saved as raw arrays so the field and mask can be analysed without retraining.
        """
        if not enable_pinn:
            return None
        xyz = gaussians.get_xyz.detach()
        N_d = xyz.shape[0]
        if hasattr(scene.train_set, 'inputs'):
            tx_all = scene.train_set.inputs[:, :3]
        else:
            _tp = scene.train_set.tx_pos
            tx_all = torch.as_tensor(np.asarray(_tp, dtype=np.float32))
        step = max(1, len(tx_all) // n_tx)
        tx_sel = tx_all[::step][:n_tx].cuda()
        recs = {'xyz': xyz.detach().cpu().numpy(),
                'opacity': gaussians.get_opacity.detach().squeeze().cpu().numpy(),
                'tx': tx_sel.detach().cpu().numpy(),
                'wavenumber': float(wavenumber)}
        u_r, u_i, m_all, lap_r, lap_i = [], [], [], [], []
        for j in range(tx_sel.shape[0]):
            xg = xyz.detach().clone().requires_grad_(True)
            t_in = tx_sel[j:j+1].expand(N_d, -1)
            _, _, _, _, ur, ui, mk = deform.step(xg, t_in)
            lr_, li_ = pinn_loss_fn.compute_laplacian_dual(ur, ui, xg)
            u_r.append(ur.detach().cpu().numpy().squeeze(-1))
            u_i.append(ui.detach().cpu().numpy().squeeze(-1))
            m_all.append(mk.detach().cpu().numpy().squeeze(-1))
            lap_r.append(lr_.detach().cpu().numpy().squeeze(-1))
            lap_i.append(li_.detach().cpu().numpy().squeeze(-1))
        recs.update(u_real=np.stack(u_r), u_imag=np.stack(u_i), mask=np.stack(m_all),
                    lap_real=np.stack(lap_r), lap_imag=np.stack(lap_i))
        np.savez_compressed(out_path, **recs)
        print(f"[physics] dumped field/mask for {tx_sel.shape[0]} Tx -> {out_path}")
        return out_path

    viewpoint_stack = None
    
    ema_loss_for_log = 0.0
    ema_pinn_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifier=scaling_modifer, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()
        _it_t0 = time.time()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
        if iteration % 1000 == 0:
            print("nums of gaussians:", gaussians.get_xyz.shape[0])

        # Pick a random Camera
        try:
            data_batch = next(scene.train_iter_dataset)
        except StopIteration:
            scene.dataset_init()
            data_batch = next(scene.train_iter_dataset)

        # Dataset-specific data unpacking + camera setup. RFID path untouched.
        if scene.dataset_type == "ble":
            # BLE: data_batch = (data_input, data_label).
            # data_input = [tx_xyz, gw_xyz] shape [B, 6]; data_label = amplitude shape [B, 1].
            data_input, data_label = data_batch
            data_input = data_input.cuda()                              # [B, 6]
            data_label = data_label.cuda()                              # [B, 1]
            B = data_input.shape[0]
            tx_pos = data_input[:, :3]                                  # [B, 3]
            # Real batching requires all samples in a batch to share gateway
            # (single camera per render call).
            if B > 1:
                gw_0 = data_input[0:1, 3:6]
                if not torch.allclose(data_input[:, 3:6], gw_0.expand(B, 3), atol=1e-5):
                    raise RuntimeError(
                        "BLE real batching requires all samples in batch to share gateway. "
                        "Set ble_batch_size=1 for multi-gateway datasets.")
            r_o = data_input[0, 3:6].detach().cpu()                     # [3]
            R = torch.eye(3).float()
            viewpoint_cam = generate_new_cam(R, r_o, resolution=(36, 9), dataset_type='ble')
        elif scene.dataset_type == "rfid":
            # RFID dataset: data_batch = (spectrum, tx_pos)
            spectrum, tx_pos = data_batch
            tx_pos = tx_pos.cuda()
            B = 1
            r_o = scene.r_o
            gateway_orientation = scene.gateway_orientation
            R = quat_to_rotation_matrix(gateway_orientation)
            viewpoint_cam = generate_new_cam(R, r_o)
        else:
            raise ValueError(f"Unknown dataset_type: {scene.dataset_type}")

        if (enable_pinn and iteration == pinn_start_iter
                and getattr(rb, 'wavenumber_mode', 'fixed') == 'adaptive'):
            with torch.no_grad():
                _xyz = gaussians.get_xyz.detach()
                _n = min(4000, _xyz.shape[0])
                _sub = _xyz[torch.randperm(_xyz.shape[0], device=_xyz.device)[:_n]]
                _d = torch.cdist(_sub, _sub)
                _d.fill_diagonal_(float('inf'))
                _nn = _d.min(dim=1).values
                _spacing = float(_nn.median())
            _lo = torch.quantile(_xyz, 0.05, dim=0)
            _hi = torch.quantile(_xyz, 0.95, dim=0)
            _diag = float(torch.linalg.norm(_hi - _lo))
            _diag_full = float(torch.linalg.norm(_xyz.max(0).values - _xyz.min(0).values))
            _nwave = float(getattr(rb, 'wavenumber_n_wave', 4.0))
            _lam_eff = max(_diag / max(_nwave, 1e-6), 1e-6)
            _k_new = float(2 * np.pi / _lam_eff)
            _samples_per_wave = _lam_eff / max(_spacing, 1e-9)
            pinn_loss_fn.k = _k_new
            pinn_loss_fn.k_squared = _k_new ** 2
            wavenumber = _k_new
            run_meta['adaptive_wavenumber'] = {
                'set_at_iter': iteration, 'k': _k_new, 'nn_spacing_median_m': _spacing,
                'scene_diag_m': _diag, 'scene_diag_full_m': _diag_full,
                'n_wave_in_scene': _nwave,
                'farfield_mode': bool(getattr(rb, 'farfield_mode', False)),
                'farfield_const': getattr(pinn_loss_fn, 'farfield_const', None),
                'lambda_eff_m': _lam_eff, 'samples_per_wavelength': _samples_per_wave,
                'n_gaussians_at_set': int(_xyz.shape[0])}
            _sigma = max(_lam_eff / 4.0, 2.0 * _spacing)
            if getattr(rb, 'source_sigma', None) is not None:
                _sigma = float(rb.source_sigma)
            pinn_loss_fn.source_sigma = _sigma
            _amp = _k_new ** 2
            pinn_loss_fn.source_amp = _amp
            run_meta['adaptive_wavenumber']['source_sigma_m'] = _sigma
            run_meta['adaptive_wavenumber']['source_amp'] = _amp
            logger.info("Adaptive wavenumber @iter %d: scene diagonal (5-95%%)=%.2f m / n_wave=%.1f -> "
                        "lambda_eff=%.3f m, k=%.3f rad/m | collocation spacing=%.4f m "
                        "(%.1f samples per wavelength) | sigma=%.3f m, A=%.1f, "
                        "%d Gaussians",
                        iteration, _diag, _nwave, _lam_eff, _k_new, _spacing,
                        _samples_per_wave, _sigma, _amp, _xyz.shape[0])

        if enable_pinn and iteration == pinn_start_iter and getattr(rb, 'farfield_mode', False):
            # Use the transmitter from this training batch for both the anchor and the loss.
            with torch.no_grad():
                distances = (gaussians.get_xyz.detach() - tx_pos[0]).norm(dim=-1)
                median_distance = float(distances.median())
            anchor = pinn_loss_fn.amp_target * max(median_distance, 1e-6)
            pinn_loss_fn.farfield_const = anchor
            run_meta['farfield_const'] = anchor
            if 'adaptive_wavenumber' in run_meta:
                run_meta['adaptive_wavenumber']['farfield_const'] = anchor
            logger.info("Far-field anchor C=%.8f at training iteration %d", anchor, iteration)

        N = gaussians.get_xyz.shape[0]
        if B > 1:
            # Tile xyz across B and tx across N for one batched deform forward.
            xyz_input_render = (gaussians.get_xyz.detach()
                                .unsqueeze(0).expand(B, N, 3).reshape(B * N, 3))
            time_input = tx_pos.unsqueeze(1).expand(B, N, 3).reshape(B * N, 3)
        else:
            xyz_input_render = gaussians.get_xyz.detach()
            time_input = tx_pos.expand(N, -1)

        # ============ Deform forward ============
        # The PINN forward always uses one tx (first in batch):
        # one Helmholtz constraint per iter, not B constraints.
        _pinn_every = max(1, int(getattr(rb, 'pinn_every', 1)))
        _pinn_step = (enable_pinn and iteration >= pinn_start_iter
                      and (iteration - pinn_start_iter) % _pinn_every == 0)
        if _pinn_step:
            if pinn_subsample_n is not None and N > pinn_subsample_n:
                # BLE: opacity-weighted subsample + dual forward.
                # Full forward for render outputs (xyz detached, no PINN autograd graph).
                d_xyz, d_rotation, d_scaling, d_signal, _, _, _ = deform.step(
                    xyz_input_render, time_input)
                # Subset forward for PINN's second-order autograd.
                with torch.no_grad():
                    opacities = gaussians.get_opacity.squeeze().detach()
                    probs = opacities.clamp(min=1e-6)
                    _scf = float(getattr(rb, 'source_collocation_frac', 0.0))
                    _sig = getattr(pinn_loss_fn, 'source_sigma', None)
                    if _scf > 0 and _sig is not None and float(getattr(rb, 'source_weight', 0.0)) > 0:
                        _dist = (gaussians.get_xyz.detach() - tx_pos[0:1]).norm(dim=-1)
                        _near = torch.nonzero(_dist < 3.0 * _sig, as_tuple=False).squeeze(-1)
                        _n_src = min(int(pinn_subsample_n * _scf), int(_near.numel()))
                        if _n_src > 0:
                            _p_near = probs[_near]
                            _sel = _near[torch.multinomial(_p_near, _n_src, replacement=False)]
                            _rest_probs = probs.clone()
                            _rest_probs[_sel] = 0.0
                            _n_rest = pinn_subsample_n - _n_src
                            _rest = torch.multinomial(_rest_probs, _n_rest, replacement=False)
                            sub_idx = torch.cat([_sel, _rest])
                        else:
                            sub_idx = torch.multinomial(probs, pinn_subsample_n, replacement=False)
                    else:
                        sub_idx = torch.multinomial(probs, pinn_subsample_n, replacement=False)
                xyz_for_pinn = gaussians.get_xyz[sub_idx].detach().clone().requires_grad_(True)
                time_input_pinn = tx_pos[0:1].expand(pinn_subsample_n, -1)
                _, _, _, _, u_real, u_imag, mask = deform.step(xyz_for_pinn, time_input_pinn)
            elif B == 1:
                # RFID always; BLE B=1 with no subsample.
                # Single forward through full Gaussian set with PINN graph attached.
                xyz_for_pinn = gaussians.get_xyz.detach().clone().requires_grad_(True)
                d_xyz, d_rotation, d_scaling, d_signal, u_real, u_imag, mask = deform.step(
                    xyz_for_pinn, time_input)
            else:
                # BLE B>1 with no subsample (rare): full forward for render +
                # separate full forward at first tx for PINN.
                d_xyz, d_rotation, d_scaling, d_signal, _, _, _ = deform.step(
                    xyz_input_render, time_input)
                xyz_for_pinn = gaussians.get_xyz.detach().clone().requires_grad_(True)
                time_input_pinn = tx_pos[0:1].expand(N, -1)
                _, _, _, _, u_real, u_imag, mask = deform.step(xyz_for_pinn, time_input_pinn)
        else:
            d_xyz, d_rotation, d_scaling, d_signal, _, _, _ = deform.step(
                xyz_input_render, time_input)
            u_real, u_imag, mask = None, None, None
            xyz_for_pinn = None


        # Reshape deform outputs for batched render
        if B > 1:
            d_xyz = d_xyz.view(B, N, 3)
            d_rotation = d_rotation.view(B, N, 4)
            d_scaling = d_scaling.view(B, N, 3)
            d_signal = d_signal.view(B, N, 3)

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        # BLE uses image[0]/image[1] as real/imag of a complex signal — must not clamp.
        clamp_render = scene.dataset_type != "ble"

        viewspace_pts_list = None  # populated only for batched BLE
        if scene.dataset_type == "ble" and B > 1:
            # Batched BLE: B renders share camera + Gaussian state; differ in deformation.
            losses_per_sample = []
            viewspace_pts_list = []
            visibility_filter_list = []
            radii_list = []
            img_b = None
            for b in range(B):
                rp = render(viewpoint_cam, gaussians, pipe, bg,
                            d_xyz[b], d_rotation[b], d_scaling[b], d_signal[b],
                            use_trained_exp=dataset.train_test_exp,
                            separate_sh=SPARSE_ADAM_AVAILABLE,
                            clamp_output=clamp_render)
                img_b = rp["render"]
                pred_b = torch.abs(torch.mean(img_b[0] + 1j * img_b[1], dim=(-1, -2)))
                losses_per_sample.append(l2_loss(pred_b, data_label[b].squeeze()))
                viewspace_pts_list.append(rp["viewspace_points"])
                visibility_filter_list.append(rp["visibility_filter"])
                radii_list.append(rp["radii"])
            loss = torch.stack(losses_per_sample).mean()
            Ll1 = loss
            ssim_value = torch.tensor(0.0)
            # Representative tensors for downstream logging
            image = img_b
            viewspace_point_tensor = viewspace_pts_list[0]
            visibility_filter = visibility_filter_list[0]
            radii = radii_list[0]
        else:
            # B==1 path (RFID always; BLE optionally).
            render_pkg = render(viewpoint_cam, gaussians, pipe, bg,
                                d_xyz, d_rotation, d_scaling, d_signal,
                                use_trained_exp=dataset.train_test_exp,
                                separate_sh=SPARSE_ADAM_AVAILABLE,
                                clamp_output=clamp_render)
            image = render_pkg["render"]
            viewspace_point_tensor = render_pkg["viewspace_points"]
            visibility_filter = render_pkg["visibility_filter"]
            radii = render_pkg["radii"]

            if scene.dataset_type == "ble":
                pred_rssi = torch.abs(torch.mean(image[0] + 1j * image[1], dim=(-1, -2)))
                loss = l2_loss(pred_rssi, data_label.squeeze(0))
                Ll1 = loss
                ssim_value = torch.tensor(0.0)
            elif scene.dataset_type == "rfid":
                channel, height, width = image.shape
                image_masked = image[0, :height, :]
                render_image_show = image_masked.reshape(1, 90, 360).cuda()
                tb_writer.add_image('render-img', render_image_show, iteration)
                pred_spectrum_real = image[0, :height, :]
                pred_spectrum_imag = image[1, :height, :]
                pred_spectrum = pred_spectrum_real + 1j * pred_spectrum_imag
                pred_spectrum = torch.abs(pred_spectrum)
                image = pred_spectrum

                gt_image = spectrum[0].cuda()  # [H, W], matching the rendered spectrum
                # RFID: L2 plus a structural-similarity term on the spectrum.
                Ll1 = l2_loss(image, gt_image)
                if FUSED_SSIM_AVAILABLE:
                    ssim_value = fused_ssim(image.unsqueeze(0).unsqueeze(0), gt_image.unsqueeze(0).unsqueeze(0))
                else:
                    ssim_value = torch_ssim(image.unsqueeze(0).unsqueeze(0), gt_image.unsqueeze(0).unsqueeze(0))
                loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)

        # Depth regularization
        Ll1depth_pure = 0.0
        Ll1depth = 0
        
        # ============ PINN loss ============
        data_loss_before_pinn = loss.detach()
        _dl = float(data_loss_before_pinn.item())
        if _dl == _dl and _dl > 0:
            data_loss_ema = _dl if data_loss_ema is None else (0.99 * data_loss_ema + 0.01 * _dl)
        pinn_loss_value = torch.tensor(0.0, device=loss.device)
        pinn_raw_loss_value = torch.tensor(0.0, device=loss.device)
        pinn_backbone_grad_norm = torch.tensor(0.0, device=loss.device)
        current_pinn_weight = 0.0
        if _pinn_step and u_real is not None:
            pinn_steps_done += 1
            # Get the source point position (transmitter position)
            source_pos = tx_pos[0]  # The PINN forward uses the first training transmitter.

            # Compute PINN loss
            pinn_loss, pinn_loss_dict = pinn_loss_fn(
                u_real=u_real,
                u_imag=u_imag,
                x=xyz_for_pinn,
                mask=mask,
                source_pos=source_pos,
                u_bc=0.0  # Dirichlet BC: u=0 on the obstacle surface
            )

            # Mask regularization loss
            mask_reg_loss, mask_reg_dict = mask_reg_loss_fn(mask)

            # PINN warmup: smoothly ramp from 0 up to pinn_weight to avoid a shock at the start point
            warmup_progress = min(1.0, (iteration - pinn_start_iter + 1) / max(1, pinn_warmup_iters))
            current_pinn_weight = pinn_weight * warmup_progress
            # BLE-only: after iter pinn_decay_start_iter, exponentially decay pinn_weight
            # toward pinn_weight_final by iter pinn_decay_end_iter.
            if iteration >= pinn_decay_start_iter:
                decay_progress = min(1.0,
                    (iteration - pinn_decay_start_iter)
                    / max(1, pinn_decay_end_iter - pinn_decay_start_iter))
                decay_ratio = pinn_weight_final / pinn_weight
                current_pinn_weight = pinn_weight * (decay_ratio ** decay_progress)

            if _pinn_every > 1 and getattr(rb, 'pinn_every_compensate', True):
                current_pinn_weight = current_pinn_weight * _pinn_every

            # Add to the total loss
            pinn_raw_loss_value = pinn_loss + mask_reg_loss
            _raw = float(pinn_raw_loss_value.detach().item())
            if (pinn_scale is None or
                    (pinn_rescale_every > 0 and iteration % pinn_rescale_every == 0)):
                if _raw > 1e-12 and data_loss_ema:
                    _new_scale = pinn_target_ratio * data_loss_ema / _raw
                    pinn_scale = _new_scale if pinn_scale is None else \
                        float(np.exp(0.7 * np.log(pinn_scale) + 0.3 * np.log(max(_new_scale, 1e-30))))
                    logger.info("PINN loss scale @iter %d: data_ema=%.4e raw_pinn=%.4e "
                                "-> scale=%.4e", iteration, data_loss_ema, _raw, pinn_scale)
                elif pinn_scale is None:
                    pinn_scale = 1.0
            pinn_loss_value = current_pinn_weight * pinn_scale * pinn_raw_loss_value
            loss = loss + pinn_loss_value

            # Diagnostic: gradient magnitude of PINN on the deform backbone (computed every 100 iters to avoid extra overhead)
            if pinn_steps_done % 25 == 0:
                backbone_params = []
                for param_group in deform.optimizer.param_groups:
                    for p in param_group["params"]:
                        if p.requires_grad:
                            backbone_params.append(p)
                if len(backbone_params) > 0:
                    backbone_grads = torch.autograd.grad(
                        outputs=pinn_loss_value,
                        inputs=backbone_params,
                        retain_graph=True,
                        allow_unused=True
                    )
                    grad_sq_sum = torch.tensor(0.0, device=loss.device)
                    for g in backbone_grads:
                        if g is not None:
                            grad_sq_sum = grad_sq_sum + torch.sum(g * g)
                    pinn_backbone_grad_norm = torch.sqrt(grad_sq_sum + 1e-12)
            
            # Log to TensorBoard
            if pinn_steps_done % 25 == 0:
                tb_writer.add_scalar('pinn/current_weight', current_pinn_weight, iteration)
                tb_writer.add_scalar('pinn/raw_loss', pinn_raw_loss_value.item(), iteration)
                tb_writer.add_scalar('pinn/grad_norm_backbone_from_weighted_loss', pinn_backbone_grad_norm.item(), iteration)
                tb_writer.add_scalar('pinn/pde_loss', pinn_loss_dict['pde_loss'], iteration)
                tb_writer.add_scalar('pinn/mean_raw_air_weight', pinn_loss_dict['mean_raw_air_weight'], iteration)
                tb_writer.add_scalar('pinn/mean_pde_air_weight', pinn_loss_dict['mean_pde_air_weight'], iteration)
                tb_writer.add_scalar('pinn/bc_loss', pinn_loss_dict['bc_loss'], iteration)
                tb_writer.add_scalar('pinn/total_pinn_loss', pinn_loss_dict['total_pinn_loss'], iteration)
                tb_writer.add_scalar('pinn/num_boundary_points', pinn_loss_dict['num_boundary_points'], iteration)
                tb_writer.add_scalar('pinn/mask_entropy', mask_reg_dict['mask_entropy_loss'], iteration)
                # Log mask statistics
                air_ratio = (mask < 0.5).float().mean().item()
                tb_writer.add_scalar('pinn/air_ratio', air_ratio, iteration)

                for _k in ('u_abs_mean', 'u_abs_rms', 'u_abs_max', 'lap_rms', 'k2u_rms',
                           'rel_residual', 'lap_over_k2u', 'pde_rel_to_source',
                           'u_rms_over_min', 'source_rms', 'source_support_frac',
                           'num_source_support_points', 'effective_source_amp', 'amp_loss'):
                    if _k in pinn_loss_dict:
                        tb_writer.add_scalar(f'physics/{_k}', pinn_loss_dict[_k], iteration)
                for _k in ('mask_mean', 'mask_std', 'mask_frac_obstacle', 'mask_frac_confident'):
                    if _k in mask_reg_dict:
                        tb_writer.add_scalar(f'physics/{_k}', mask_reg_dict[_k], iteration)
                _every = max(1, int(getattr(rb, 'collapse_check_every', 2000))
                             // max(1, _pinn_every))
                if pinn_steps_done % _every == 0:
                    _urms = pinn_loss_dict.get('u_abs_rms', float('nan'))
                    _mstd = mask_reg_dict.get('mask_std', float('nan'))
                    _prel = pinn_loss_dict.get('pde_rel_to_source',
                                               pinn_loss_dict.get('rel_residual', float('nan')))
                    _c = collapse_monitor['criteria']
                    if collapse_monitor.get('u_rms_at_start') is None and _urms == _urms:
                        collapse_monitor['u_rms_at_start'] = _urms
                    _u0 = collapse_monitor.get('u_rms_at_start')
                    _viol = []
                    if _u0 and _urms == _urms and _urms < _c['u_rms_frac_of_start'] * _u0:
                        _viol.append('u_decayed_vs_start')
                    if _urms == _urms and _urms < _c['u_rms_min']:
                        _viol.append('u_amplitude')
                    _uom = pinn_loss_dict.get('u_rms_over_min', float('nan'))
                    rec_uom = _uom
                    if _mstd == _mstd and _mstd < _c['mask_std_min']:
                        _viol.append('mask_constant')
                    if ('pde_rel_to_source' in pinn_loss_dict
                            and _prel == _prel and _prel > _c['pde_rel_max']):
                        _viol.append('pde_no_better_than_zero_field')
                    rec = {'iter': iteration, 'u_rms': _urms, 'mask_std': _mstd,
                           'pde_rel': _prel, 'u_over_target': rec_uom,
                           'u_over_start': (_urms / _u0) if _u0 else None,
                           'violations': _viol}
                    collapse_monitor['n_checks'] += 1
                    if _viol:
                        collapse_monitor['n_violations'] += 1
                    if (len(collapse_monitor['checks']) < 200
                            or collapse_monitor['n_checks'] % 10 == 0):
                        collapse_monitor['checks'].append(rec)
                    if _viol and (collapse_monitor['worst'] is None
                                  or len(_viol) >= len(collapse_monitor['worst']['violations'])):
                        collapse_monitor['worst'] = rec

                if pinn_steps_done % max(1, 5000 // max(1, _pinn_every)) == 0:
                    logger.info(
                        "physics iter %d | |u|_rms=%.4e |u|_max=%.4e | lap_rms=%.4e "
                        "k2u_rms=%.4e | rel_resid=%.4f lap/k2u=%.4f | "
                        "L_PDE/src=%.4f u/u_min=%.2f | src_sup=%d(%.2f%%) effA=%.1f | "
                        "mask_mean=%.4f mask_std=%.3e frac_obst=%.3f frac_conf=%.3f",
                        iteration, pinn_loss_dict.get('u_abs_rms', float('nan')),
                        pinn_loss_dict.get('u_abs_max', float('nan')),
                        pinn_loss_dict.get('lap_rms', float('nan')),
                        pinn_loss_dict.get('k2u_rms', float('nan')),
                        pinn_loss_dict.get('rel_residual', float('nan')),
                        pinn_loss_dict.get('lap_over_k2u', float('nan')),
                        pinn_loss_dict.get('pde_rel_to_source', float('nan')),
                        pinn_loss_dict.get('u_rms_over_min', float('nan')),
                        pinn_loss_dict.get('num_source_support_points', -1),
                        100.0 * pinn_loss_dict.get('source_support_frac', float('nan')),
                        pinn_loss_dict.get('effective_source_amp', float('nan')),
                        mask_reg_dict.get('mask_mean', float('nan')),
                        mask_reg_dict.get('mask_std', float('nan')),
                        mask_reg_dict.get('mask_frac_obstacle', float('nan')),
                        mask_reg_dict.get('mask_frac_confident', float('nan')))
                    run_meta['last_physics_diag'] = {
                        'iteration': iteration,
                        **{k: v for k, v in pinn_loss_dict.items() if isinstance(v, (int, float))},
                        **{k: v for k, v in mask_reg_dict.items() if isinstance(v, (int, float))},
                    }

        # BLE-only gradient accumulation; RFID always uses grad_accum_steps=1
        # so this divide-by-one is a no-op for RFID.
        if scene.dataset_type == "ble":
            (loss / opt.grad_accum_steps).backward()
        else:
            loss.backward()


        iter_end.record()

        _phase = 'pinn_active' if (enable_pinn and iteration >= pinn_start_iter) else 'pre_pinn'
        phase_timing[_phase]['iters'] += 1
        phase_timing[_phase]['sec'] += time.time() - _it_t0

        with torch.no_grad():

            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "Loss": f"{loss.detach().item():.{7}f}",
                    "PINN_loss": f"{pinn_loss_value.detach().item():.{7}f}",
                    "PINN_w": f"{current_pinn_weight:.6f}"
                })
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            
            tb_writer.add_scalar('train/data_loss_before_pinn', data_loss_before_pinn.item(), iteration)
            tb_writer.add_scalar('train/data_loss_minus_pinn_term', (loss - pinn_loss_value).item(), iteration)
            tb_writer.add_scalar('train/pinn_term_added', pinn_loss_value.item(), iteration)
            tb_writer.add_scalar('train_loss', loss.item(), iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)

            if iteration % 1000 == 0:
                logger.info(
                    "iter %d | loss=%.6f | pinn_loss=%.6f | pinn_w=%.6f | gaussians=%d",
                    iteration, loss.item(), pinn_loss_value.item(),
                    current_pinn_weight, scene.gaussians.get_xyz.shape[0]
                )

            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning.
                # For batched BLE (B>1) accumulate stats from every render in the iter.
                if viewspace_pts_list is not None:
                    for _vp, _vf, _rd in zip(viewspace_pts_list,
                                             visibility_filter_list,
                                             radii_list):
                        gaussians.max_radii2D[_vf] = torch.max(
                            gaussians.max_radii2D[_vf], _rd[_vf])
                        gaussians.add_densification_stats(_vp, _vf)
                else:
                    gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    with torch.no_grad():
                        grads = (gaussians.xyz_gradient_accum / gaussians.denom).nan_to_num()
                        if tb_writer:
                            tb_writer.add_scalar('stats/max_grad', grads.max().item(), iteration)
                            tb_writer.add_scalar('stats/mean_grad', grads.mean().item(), iteration)
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    # Only prune when the number of gaussians is large enough
                    min_opacity = opt.min_opacity if gaussians.get_xyz.shape[0] > 1000 else 0.0
                    gaussians.densify_and_prune(opt.densify_grad_threshold, min_opacity, scene.cameras_extent, size_threshold, radii)
                
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # Optimizer step. BLE accumulates grad_accum_steps backward passes
            # before stepping; RFID has grad_accum_steps=1 so it steps every iter.
            do_optim_step = (scene.dataset_type != "ble") or (iteration % opt.grad_accum_steps == 0)
            if iteration < opt.iterations and do_optim_step:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none=True)

                gaussians.optimizer.step()
                gaussians.update_learning_rate(iteration)
                deform.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                deform.optimizer.zero_grad()
                deform.update_learning_rate(iteration)

                # PINN optimizer: only step after PINN has started
                if enable_pinn and iteration >= pinn_start_iter and deform.pinn_optimizer is not None:
                    deform.pinn_optimizer.step()
                    deform.pinn_optimizer.zero_grad()
                    deform.update_pinn_learning_rate(iteration, pinn_start_iter)

            


            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                # Save to the original location (backward compatible)
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")
                # Save to the model_weight folder (organized by dataset, keep at most 10)
                save_model_weight(gaussians, deform, iteration, scene.datadir, max_files=10)
           
            if iteration in testing_iterations:
                torch.cuda.empty_cache()
                
                logger.info("Evaluating %s at iteration %d", eval_split, iteration)
                iteration_path = os.path.join(logdir, 'pred_spectrum', str(iteration))
                os.makedirs(iteration_path, exist_ok=True) 
                full_path = os.path.join(logdir, str(iteration))
                os.makedirs(full_path, exist_ok=True)
                save_img_idx = 0
                
                

                # Choose a different evaluation method depending on the dataset type
                if scene.dataset_type == "ble":
                    # BLE: median absolute error (dB) and RMSE (dB). The prediction is
                    # |mean(real + i*imag)| over (H, W), converted to dB.
                    def _ble_eval_one(test_scene_obj, result_dir):
                        os.makedirs(result_dir, exist_ok=True)
                        errs_db, preds_db, gts_db = [], [], []
                        for test_input, test_label in tqdm(test_scene_obj.test_iter,
                                                           desc=f"BLE-eval {os.path.basename(result_dir)}"):
                            inputs = test_input.cuda()                          # [B, 6]
                            gt_amp = test_label.cuda()                          # [B, 1]
                            tx_pos_e = inputs[:, :3]
                            gw_pos_e = inputs[0, 3:6].detach().cpu()
                            R_e = torch.eye(3).float()
                            cam_e = generate_new_cam(R_e, gw_pos_e,
                                                     resolution=(36, 9),
                                                     dataset_type='ble')
                            N_e = gaussians.get_xyz.shape[0]
                            time_in = tx_pos_e.expand(N_e, -1)
                            d_xyz_e, d_rot_e, d_sca_e, d_sig_e, _, _, _ = deform.step(
                                gaussians.get_xyz.detach(), time_in)
                            img_e = render(cam_e, gaussians, pipe, bg,
                                           d_xyz_e, d_rot_e, d_sca_e, d_sig_e,
                                           clamp_output=False)["render"]
                            # Same prediction formula as the training forward: |mean(complex)|.
                            pred_amp = torch.abs(torch.mean(img_e[0] + 1j * img_e[1], dim=(-1, -2)))
                            pred_db = float(amplitude2rssi(pred_amp.item()))
                            gt_db = float(amplitude2rssi(gt_amp.item()))
                            errs_db.append(abs(pred_db - gt_db))
                            preds_db.append(pred_db)
                            gts_db.append(gt_db)
                        errs_arr = np.array(errs_db)
                        med = float(np.median(errs_arr))
                        rmse = float(np.sqrt(np.mean(errs_arr ** 2)))
                        mean_ae = float(np.mean(errs_arr))
                        np.savetxt(os.path.join(result_dir, 'ble_errors_db.txt'), errs_db, fmt='%.2f')
                        np.savetxt(os.path.join(result_dir, 'ble_pred_db.txt'), preds_db, fmt='%.2f')
                        np.savetxt(os.path.join(result_dir, 'ble_gt_db.txt'), gts_db, fmt='%.2f')
                        with open(os.path.join(result_dir, 'ble_summary.txt'), 'w') as f:
                            f.write(f"Median AE: {med:.2f} dB\n")
                            f.write(f"Mean AE:   {mean_ae:.2f} dB\n")
                            f.write(f"RMSE:      {rmse:.2f} dB\n")
                            f.write(f"Samples:   {len(errs_db)}\n")
                        return med, mean_ae, rmse, len(errs_db)

                    med, mean_ae, rmse, n_samp = _ble_eval_one(scene, full_path)
                    run_meta.setdefault('trajectory', {})[str(iteration)] = {
                        'median_ae_db': med, 'mean_ae_db': mean_ae, 'rmse_db': rmse,
                        f'n_{eval_split}': n_samp, 'errors_file': os.path.join(full_path, 'ble_errors_db.txt'),
                    }
                    print(f"BLE | Median AE: {med:.2f} dB | Mean AE: {mean_ae:.2f} dB | "
                          f"RMSE: {rmse:.2f} dB | Samples: {n_samp}")
                    logger.info("BLE | Median AE = %.2f dB | Mean AE = %.2f dB | RMSE = %.2f dB",
                                med, mean_ae, rmse)
                    tb_writer.add_scalar(f'{eval_split}/median_ae_db', med, iteration)
                    tb_writer.add_scalar(f'{eval_split}/rmse_db', rmse, iteration)


                else:
                    all_ssim = []
                    all_pixel_error = []
                    for eval_spectrum, eval_tx in scene.test_iter:

                        r_o = scene.r_o
                        gateway_orientation = scene.gateway_orientation
                        R = quat_to_rotation_matrix(gateway_orientation)
                        eval_tx = eval_tx.cuda()
                        viewpoint_cam = generate_new_cam(R, r_o)
                        N = gaussians.get_xyz.shape[0]
                        time_input = eval_tx.expand(N, -1)
                        d_xyz, d_rotation, d_scaling, d_signal, _, _, _ = deform.step(gaussians.get_xyz.detach(), time_input)

                        render_pkg = render(viewpoint_cam, gaussians, pipe, bg,d_xyz, d_rotation, d_scaling, d_signal)

                        image = render_pkg["render"]
                        channel,height, width = image.shape
                        pred_spectrum_real = image[0,:height, :]
                        pred_spectrum_imag = image[1,:height, :]
                        pred_spectrum = pred_spectrum_real + 1j * pred_spectrum_imag
                        pred_spectrum = torch.abs(pred_spectrum)

                        ## save predicted spectrum
                        pred_spectrum = pred_spectrum.detach().cpu().numpy()
                        gt_spectrum = eval_spectrum.squeeze(0).detach().cpu().numpy()


                        pixel_error = np.mean(abs(pred_spectrum - gt_spectrum))
                        ssim_i = skimage_ssim(pred_spectrum, gt_spectrum, data_range=1, channel_axis=None)
                        paint_spectrum_compare(pred_spectrum, gt_spectrum,
                                            save_path=os.path.join(iteration_path,
                                                                    f'{save_img_idx}.png'))
                        all_pixel_error.append(pixel_error)
                        all_ssim.append(ssim_i)
                        save_img_idx += 1

                    mean_pixel_error = np.mean(all_pixel_error)
                    median_ssim = np.median(all_ssim)
                    mean_ssim = np.mean(all_ssim)
                    run_meta.setdefault('trajectory', {})[str(iteration)] = {
                        'median_ssim': float(median_ssim), 'mean_ssim': float(mean_ssim),
                        'mean_pixel_error': float(mean_pixel_error), f'n_{eval_split}': len(all_ssim),
                    }
                    logger.info(eval_split.capitalize() + " summary: Mean pixel error = {:.6f}, Median SSIM = {:.6f}, Mean SSIM = {:.6f}".format(
                        mean_pixel_error, median_ssim, mean_ssim
                    ))
                    print(eval_split.capitalize() + " summary: Mean pixel error = {:.6f}, Median SSIM = {:.6f}, Mean SSIM = {:.6f}".format(
                        mean_pixel_error, median_ssim, mean_ssim
                    ))
                    np.savetxt(os.path.join(full_path, 'all_ssim.txt'), all_ssim, fmt='%.4f')

                torch.cuda.empty_cache()

    if enable_pinn:
        cm = collapse_monitor
        cm['collapse_free'] = (cm['n_checks'] > 0 and cm['n_violations'] == 0)
        cm['violation_rate'] = (cm['n_violations'] / cm['n_checks']) if cm['n_checks'] else None
        run_meta['collapse_monitor'] = cm
        run_meta['pinn_scale_final'] = pinn_scale
        run_meta['pinn_steps_done'] = pinn_steps_done
        run_meta['data_loss_ema_final'] = data_loss_ema
        logger.info("Collapse monitor: %d checks, %d violations, collapse_free=%s",
                    cm['n_checks'], cm['n_violations'], cm['collapse_free'])
    run_meta['wall_seconds'] = time.time() - run_t0
    run_meta['peak_gpu_mem_gb'] = torch.cuda.max_memory_allocated() / 1024 ** 3
    run_meta['n_gaussians_final'] = int(gaussians.get_xyz.shape[0])
    for _ph, _d in phase_timing.items():
        run_meta[f'{_ph}_iters'] = _d['iters']
        run_meta[f'{_ph}_sec'] = _d['sec']
        run_meta[f'{_ph}_it_per_s'] = (_d['iters'] / _d['sec']) if _d['sec'] > 0 else None
    try:
        run_meta['inference'] = _benchmark_inference()
    except Exception as e:
        logger.warning("inference benchmark failed: %s", e)
        run_meta['inference'] = None
    if getattr(rb, 'dump_field', False):
        # Per-run model copy. model_weight/<dataset>/<iter>.pth is keyed only by dataset and
        # iteration, so concurrent runs on the same dataset overwrite each other there;
        # the analysis scripts need a checkpoint that is unambiguously this run's.
        try:
            _mp = os.path.join(logdir, 'final_model.pth')
            torch.save({'iteration': opt.iterations,
                        'gaussians': gaussians.capture(),
                        'deform': deform.deform.state_dict(),
                        'enable_pinn': bool(enable_pinn),
                        'run_meta': {k: v for k, v in run_meta.items() if k != 'trajectory'}},
                       _mp)
            run_meta['model_dump'] = _mp
            print(f"Model written to {_mp}")
        except Exception as e:
            logger.warning("model dump failed: %s", e)
        try:
            run_meta['field_dump'] = _dump_physics_field(
                os.path.join(logdir, 'physics_field.npz'))
        except Exception as e:
            logger.warning("field dump failed: %s", e)
            run_meta['field_dump'] = None
    if scene.dataset_type == 'ble':
        _traj = run_meta.get('trajectory', {})
        if _traj:
            _final_it = max(_traj, key=lambda k: int(k))
            run_meta['final_median_ae_db'] = _traj[_final_it]['median_ae_db']
            if eval_split == 'validation':
                run_meta['best_iter'] = min(_traj, key=lambda step: _traj[step]['median_ae_db'])
                run_meta['best_median_ae_db'] = _traj[run_meta['best_iter']]['median_ae_db']
    logger.info("run_meta: %s", json.dumps({k: v for k, v in run_meta.items() if k != 'trajectory'}))
    _rj = getattr(rb, 'results_json', None)
    if _rj:
        os.makedirs(os.path.dirname(os.path.abspath(_rj)), exist_ok=True)
        with open(_rj, 'w') as f:
            json.dump(run_meta, f, indent=2)
        print(f"Results written to {_rj}")
    with open(os.path.join(logdir, 'run_meta.json'), 'w') as f:
        json.dump(run_meta, f, indent=2)

def prepare_output_and_logger(args,time):    
    if not args.model_path:
        args.model_path = os.path.join("./output/", time)
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    if not TENSORBOARD_FOUND:
        raise RuntimeError("Training requires tensorboard. Install the dependencies in environment.yml.")
    return SummaryWriter(args.model_path)

# Physics-branch settings of the full model (BLE and RFID).
FULL_MODEL = dict(
    source_weight=1.0, source_sigma=None, source_collocation_frac=0.25,
    sommerfeld_on=True, sommerfeld_weight=0.05, farfield_weight=1.0,
    amp_weight=1.0, amp_target=0.3,
    mask_balance_target=0.2, mask_balance_weight=10.0,
    wavenumber_mode='adaptive', wavenumber_n_wave=4.0, field_multires=4,
    pinn_every=4, pinn_every_compensate=True,
    pinn_target_ratio=1.0, pinn_rescale_every=5000, collapse_check_every=2000,
)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.74")
    parser.add_argument('--port', type=int, default=6074) 
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--eval_split", choices=("validation", "test"), default="validation",
                        help="Validate on a holdout of the training IDs or test the locked final step.")
    parser.add_argument("--eval_iterations", "--test_iterations", dest="eval_iterations",
                        nargs="+", type=int, help="Validation checkpoints. Official test uses only --iterations.")
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30000, 60000, 100000, 150000, 200000, 250000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument('--disable_viewer', action='store_true', default=False)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[30000, 60000, 100000, 150000, 200000, 250000])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--dataset_type', type=str, default='rfid', choices=['rfid', 'ble'],
                        help='Dataset type: rfid or ble')
    parser.add_argument('--seed', type=int, default=0, help='RNG seed')
    parser.add_argument('--tag', type=str, default=None, help='Run label recorded in results')
    parser.add_argument('--results_json', type=str, default=None,
                        help='Write final metrics + timing to this JSON path')
    parser.add_argument('--dump_field', action='store_true', default=False,
                        help='Dump learned wave field / mask at Gaussian centres on finish')
    parser.add_argument('--pinn_start_iter', type=int, default=None,
                        help='Iteration at which the physics loss starts (default: per dataset)')
    parser.add_argument('--pinn_warmup_iters', type=int, default=None,
                        help='Linear warm-up length of the physics loss (default: per dataset)')
    parser.add_argument('--pinn_subsample_n', type=int, default=None,
                        help='Collocation subsample size; -1 uses every Gaussian (default: per dataset)')

    args = parser.parse_args(sys.argv[1:])
    if args.start_checkpoint and args.eval_split == 'test':
        parser.error("Official test runs require a fresh fit on the official training IDs.")

    # Which optimization params the user set explicitly on the command line. BLE_OVERRIDES
    # is applied after argparse, so without this check it silently clobbers any CLI value
    # for iterations / init_num_points / densify_* etc.
    _explicit_cli = set()
    for _tok in sys.argv[1:]:
        if _tok.startswith('--'):
            _explicit_cli.add(_tok[2:].split('=')[0])

    # The full PINN-GS model. RFID spectra are measured far from the tags, so the
    # RFID branch uses the far-field formulation instead of the source term.
    for _k, _v in FULL_MODEL.items():
        setattr(args, _k, _v)
    args.farfield_mode = (args.dataset_type == 'rfid')

    opt_params = op.extract(args)
    if args.dataset_type == "ble":
        OptimizationParams.apply_ble_overrides(opt_params, skip=_explicit_cli)

    args.save_iterations.append(opt_params.iterations)
    if args.eval_split == 'test':
        if args.eval_iterations and set(args.eval_iterations) != {opt_params.iterations}:
            parser.error("--eval_split test evaluates only at the locked --iterations value")
        args.eval_iterations = [opt_params.iterations]
    else:
        requested = args.eval_iterations or [30000, 60000, 150000, 200000, 250000]
        args.eval_iterations = sorted({n for n in requested if 0 < n <= opt_params.iterations}
                                      | {opt_params.iterations})

    torch.cuda.set_device(args.gpu)
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    print(f"seed={args.seed} dataset_type={args.dataset_type} tag={args.tag}")

    # Start GUI server, configure and run training
    if not args.disable_viewer:
        network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    training(lp.extract(args), opt_params, pp.extract(args), args.eval_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from, args.dataset_type, rb=args)

    # All done
    print("\nTraining complete.")
