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

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree =0
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._depths = ""
        self._resolution = -1
        self._white_background = False
        self.train_test_exp = False
        self.data_device = "cuda"
        self.eval = False
        self.datadir = "data/RFID/data/s23"  # dataset directory
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        self.antialiasing = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    # BLE-specific hyperparameters, applied via apply_ble_overrides when
    # dataset_type=='ble'. Mirrors WRF-GSplus reference repo DATASET_CONFIGS['ble'].
    BLE_OVERRIDES = {
        'iterations': 200_000,

        'position_lr_init': 0.0005,
        'position_lr_final': 0.000005,
        'position_lr_max_steps': 300_000,
        'deform_lr_max_steps': 2_000_000,
        'feature_lr': 0.0025,
        'opacity_lr': 0.025,
        # Densification regime (long-window): grow a stable Gaussian set, then freeze the count
        # before the PINN regularizer engages.
        'densification_interval': 1_000,
        'opacity_reset_interval': 30_000,
        'densify_from_iter': 5_000,
        'densify_until_iter': 50_000,
        'densify_grad_threshold': 0.001,
        'min_opacity': 0.005,
        'ble_batch_size': 1,                # 3DGS canonical (no batching)
        'grad_accum_steps': 32,
        'init_num_points': 5000,
    }

    def __init__(self, parser):
        self.iterations = 250_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 200_000
        self.deform_lr_max_steps = 600_000

        self.feature_lr = 0.0025#0.0025
        self.opacity_lr = 0.025
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.exposure_lr_init = 0.01
        self.exposure_lr_final = 0.001
        self.exposure_lr_delay_steps = 0
        self.exposure_lr_delay_mult = 0.0
        self.percent_dense = 0.01
        self.lambda_dssim = 0.7   # RFID only: weight of the (1 - SSIM) term
        self.densification_interval = 200
        self.opacity_reset_interval = 15_000
        self.densify_from_iter = 500
        self.densify_until_iter = 30_000
        self.densify_grad_threshold = 0.0004
        self.depth_l1_weight_init = 1.0
        self.depth_l1_weight_final = 0.01
        self.min_opacity = 0.01
        self.random_background = False
        self.optimizer_type = "default"
        # BLE-only knobs; RFID defaults below are no-ops for the RFID path.
        self.grad_accum_steps = 1       # RFID: no accumulation
        self.init_num_points = 50000    # RFID: matches gaussian_init() default
        self.ble_batch_size = 1         # RFID: no batching (renderer is per-camera)
        super().__init__(parser, "Optimization Parameters")

    @classmethod
    def apply_ble_overrides(cls, opt, skip=None):
        """Overwrite BLE-relevant fields on `opt` with values in BLE_OVERRIDES.
        Only call when dataset_type=='ble'.

        Args:
            skip: set of parameter names the caller set explicitly on the command line.
                Those keep the CLI value instead of being clobbered by BLE_OVERRIDES --
                without this the auto-generated ParamGroup flags are dead for BLE.
        """
        skip = skip or set()
        for key, value in cls.BLE_OVERRIDES.items():
            if key in skip:
                continue
            setattr(opt, key, value)
        return opt

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
