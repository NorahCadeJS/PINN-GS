# Sensys 2027 Short Paper: Rendering the Field, Obeying the Physics: Scene-Aware 3D Gaussian Splatting for Wireless Radiation Fields

PINN-GS reconstructs wireless radiation fields with 3D Gaussian splatting and a scene-aware Helmholtz physics branch. A shared backbone feeds the Gaussian rendering branch and the physics branch. The physics branch predicts a wave field and a soft air/obstacle mask, and is used only during training. The training entry point supports BLE RSSI and RFID spatial spectra.

## Installation

Use Linux with an NVIDIA GPU and a CUDA-capable PyTorch installation. The environment below targets Python 3.11, PyTorch 2.4 and CUDA 12.1. Build the CUDA extensions from the repository root after activating the environment.

```sh
conda env create -f environment.yml
conda activate wrfgsplus
python -m pip install --no-build-isolation ./submodules/simple-knn ./submodules/diff-gaussian-rasterization ./submodules/fused-ssim
python train.py --help
```

## Data

Supply a dataset directory with its published train and test indices. Data and trained weights are distributed separately. RFID spectra use the [NeRF² data layout](https://github.com/XPengZhao/NeRF2).

| Dataset | Files | One row of each index file |
| --- | --- | --- |
| Wifi-RSSI | `tx_pos.csv`, `gateway_position.yml`, `gateway_rssi.csv`, `train_index.txt`, `test_index.txt` | Zero-based transmitter row and gateway column |
| RFID | `tx_pos.csv`, `gateway_info.yml`, `spectrum/*.png`, `train_index.txt`, `test_index.txt` | One-based transmitter row, using the PNG filename stem including any leading zeros |

Training checks the indices for duplicate IDs and train/test overlap. Supply the original split files when either file is missing or malformed.

The indoor RSSI datasets (Room 1 and Room 2, 2.4 GHz and 5 GHz) come from GAI-NeRF ([Paper](https://ieeexplore.ieee.org/abstract/document/11571298?casa_token=smDaSBSOK-oAAAAA:1_n3KxnLJqUARq8ewEmtuD2-nFLAbz-BMCBi9pJHePsb45DTYHvaORqAqGif8ksSUhU3sS8HGcQ)) and are available on [Hugging Face](https://huggingface.co/datasets/NorahCS/GAT-series_Dataset).

## Training and evaluation

`train.py` always trains the full PINN-GS model. The data loss is L2 for BLE, and L2 plus a structural-similarity term for RFID spectra (`--lambda_dssim`, default 0.7). RFID uses the far-field form of the physics branch, because the spectra are measured far from the tags.

Validation is the default. The loader holds out 10% of the supplied training IDs using a fixed split seed of 0. Reuse the same index files and row order across runs. The training seed controls model initialization.

```sh
python train.py --dataset_type ble --datadir data/room/BLE-2.4G \
  --gpu 0 --disable_viewer --iterations 200000 \
  --eval_split validation --eval_iterations 30000 60000 150000 200000

python train.py --dataset_type rfid --datadir data/RFID/s23 \
  --gpu 0 --disable_viewer --iterations 250000 --eval_split validation
```

Choose the training step on validation. For the final run, keep the settings, start a fresh fit with the official training IDs, and pass `--eval_split test`. For example, if validation selected 150,000 steps for the BLE run above, run

```sh
python train.py --dataset_type ble --datadir data/room/BLE-2.4G \
  --gpu 0 --disable_viewer --iterations 150000 \
  --eval_split test --seed 0 --results_json results/ble_test.json
```

The official test is evaluated once, at the locked final step. The result JSON records the split, seed, sample counts and per-step metrics. BLE reports the median absolute RSSI error (MedAE, dB). RFID reports the median of the per-spectrum SSIM scores.



## License

This code accompanies a short paper submitted to ACM/IEEE SenSys 2027. The license will be announced when the paper is published; see `LICENSE`. Third-party components keep their own licenses, listed in `NOTICE`. The 3D Gaussian Splatting rasterizer and the files derived from it are licensed for non-commercial research and evaluation use only.

## Acknowledgments

PINN-GS builds on WRF-GS+ and 3D Gaussian Splatting. See the [WRF-GS paper](https://arxiv.org/abs/2412.04832) and the [3DGS repository](https://github.com/graphdeco-inria/gaussian-splatting).
