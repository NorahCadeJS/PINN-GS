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

import os
import random
import json
import numpy as np
import torch
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
from torch.utils.data import DataLoader
from scene.dataloader import *
import yaml
from scene.deform_model import DeformModel


class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, shuffle=True, dataset_type='rfid', reinit_gaussians=True, ble_batch_size=1, eval_split='test'):
        """b
        :param path: Path to colmap scene main folder.
        :param ble_batch_size: BLE-only real batch size; RFID always uses 1.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians
        # BLE supports real batching; RFID stays at 1 (renderer is per-camera).
        self.batch_size = ble_batch_size if dataset_type == 'ble' else 1
        self.datadir = args.datadir  # get dataset directory from arguments
        self.dataset_type = dataset_type  # explicitly passed in by the caller
        self.cameras_extent = 2
        
        file_name = {
            'rfid': 'gateway_info.yml',
            'ble': 'gateway_position.yml',
            'mimo': 'base-station.yml',
        }



        # if dataset_type == 'mimo':
        #     self.datadir = "data/MIMO/Raw-CSI-Data"
        # elif dataset_type == 'rfid':
        #     self.datadir = "data_test200"
        # elif dataset_type == 'ble':
        #     self.datadir = "data/BLE"
        
        yaml_file_path = os.path.join(self.datadir, file_name[dataset_type])
        with open(yaml_file_path, 'r') as file:
            data = yaml.safe_load(file)
        if dataset_type == 'rfid': 
            self.r_o = torch.tensor([data['gateway1']['position']], dtype=torch.float32)
            self.gateway_orientation = torch.tensor([data['gateway1']['orientation']], dtype=torch.float32)
        elif dataset_type == 'ble':     
            self.r_o = torch.tensor([pos for pos in data.values()], dtype=torch.float32)
            self.gateway_orientation = torch.tensor([0,0,0,1.0])
        # elif dataset_type == 'mimo':
        #     self.alpha_res, self.beta_res = 36, 9
        #     self.r_o = torch.tensor([data["base_station"]], dtype=torch.float32).squeeze()
        #     self.r_o = self.r_o.mean(dim=0)# use the centroid as the base station position
        #     G = self.r_o.shape[0]
        #     self.gateway_orientation = np.array([0,0,0,1.0])
    
        

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}

        # select the corresponding dataset class based on dataset_type
        if self.dataset_type not in dataset_dict:
            raise ValueError(f"Unknown dataset_type: {self.dataset_type}. Available types: {list(dataset_dict.keys())}")
        
        dataset = dataset_dict[self.dataset_type]
        train_ids, eval_ids = read_split_indices(self.datadir, self.dataset_type, eval_split)
        self.train_set = dataset(self.datadir, train_ids)
        self.test_set = dataset(self.datadir, eval_ids)

        # Reinitialize Gaussian positions inside the actual scene bounds.
        # Default gaussian_init() uses randn*8 centered at origin -> most points
        # land outside BLE's [0,~10] meter room and produce overflow / NaN.
        # Skip when building a Scene for cross-scene eval (reinit_gaussians=False)
        # so we don't overwrite the trained gaussians.
        if self.dataset_type == 'ble' and reinit_gaussians:
            all_pos = torch.cat([
                self.train_set.inputs[:, :3],   # TX positions
                self.train_set.inputs[:, 3:6],  # GW positions
            ], dim=0)
            pos_min = all_pos.min(dim=0).values.cuda()
            pos_max = all_pos.max(dim=0).values.cuda()
            margin = (pos_max - pos_min) * 0.05
            N = self.gaussians.get_xyz.shape[0]
            with torch.no_grad():
                from simple_knn._C import distCUDA2
                new_xyz = (torch.rand((N, 3), device="cuda")
                           * (pos_max - pos_min + 2 * margin)
                           + (pos_min - margin))
                self.gaussians._xyz.data = new_xyz
                dist2 = torch.clamp_min(distCUDA2(new_xyz), 1e-7)
                self.gaussians._scaling.data = (
                    torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3))
                self.gaussians.max_radii2D = torch.zeros(N, device="cuda")
            print(f"[BLE] Gaussians reinitialized in scene bounds "
                  f"[{pos_min.cpu().numpy().round(3)}, "
                  f"{pos_max.cpu().numpy().round(3)}]")

        nw_train = 0 if self.dataset_type == 'ble' else int(os.environ.get('RFID_WORKERS', '2'))
        self.train_iter = DataLoader(
            self.train_set, batch_size=self.batch_size,
            shuffle=True, num_workers=nw_train,
            pin_memory=True,
            persistent_workers=(nw_train > 0),
            prefetch_factor=(4 if nw_train > 0 else None),
        )
        # Test loader: B=1 for clarity (eval doesn't benefit from batching).
        nw_test = 0 if self.dataset_type == 'ble' else int(os.environ.get('RFID_WORKERS', '2'))
        self.test_iter = DataLoader(
            self.test_set, batch_size=1,
            shuffle=False, num_workers=nw_test, generator=torch.Generator().manual_seed(0),
            pin_memory=True, persistent_workers=(nw_test > 0),
        )


    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))


    def dataset_init(self):
        self.train_iter_dataset = iter(self.train_iter)
        
    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]
