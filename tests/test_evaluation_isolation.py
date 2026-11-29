"""Regression tests for split integrity and the RFID far-field calibration."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from scene.dataloader import read_split_indices


ROOT = Path(__file__).resolve().parents[1]


class SplitTests(unittest.TestCase):
    def test_validation_comes_from_train_and_rfid_names_are_preserved(self):
        with TemporaryDirectory() as directory:
            data = Path(directory)
            train = [f"{i:05}" for i in range(1, 31)]
            (data / "train_index.txt").write_text("\n".join(train))
            (data / "test_index.txt").write_text("00031\n")
            fit, val = read_split_indices(data, "rfid", "validation")
            self.assertEqual((len(fit), len(val)), (27, 3))
            self.assertEqual(set(fit) | set(val), set(train))
            self.assertTrue(set(fit).isdisjoint(val))
            np.testing.assert_array_equal(val, read_split_indices(data, "rfid", "validation")[1])
            test_fit, test = read_split_indices(data, "rfid", "test")
            self.assertEqual(train, test_fit.tolist())
            self.assertEqual(test.tolist(), ["00031"])

    def test_invalid_and_overlapping_indices_are_rejected_without_writes(self):
        cases = [("ble", "1 0\n", "1 0\n"), ("ble", "1\n2\n", "3\n"),
                 ("rfid", "00001\n2\n", "01\n"), ("rfid", "1\n01\n", "2\n")]
        with TemporaryDirectory() as directory:
            data = Path(directory)
            for kind, train, test in cases:
                with self.subTest(kind=kind, train=train, test=test):
                    (data / "train_index.txt").write_text(train)
                    (data / "test_index.txt").write_text(test)
                    with self.assertRaises(ValueError):
                        read_split_indices(data, kind, "test")
                    self.assertEqual((data / "train_index.txt").read_text(), train)
                    self.assertEqual((data / "test_index.txt").read_text(), test)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class FarFieldTests(unittest.TestCase):
    def test_reversing_validation_after_step_two_preserves_training_anchor(self):
        # Start the physics loss immediately after a mid-training evaluation; the far-field
        # anchor must come from the training transmitter, never from the evaluation loop.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "rfid"
            spectra = data / "spectrum"
            spectra.mkdir(parents=True)
            ids = [f"{i:05}" for i in range(1, 32)]
            (data / "train_index.txt").write_text("\n".join(ids[:-1]))
            (data / "test_index.txt").write_text(ids[-1])
            (data / "gateway_info.yml").write_text(
                "gateway1:\n  position: [0.0, 0.0, 0.0]\n  orientation: [0.0, 0.0, 0.0, 1.0]\n")
            (data / "tx_pos.csv").write_text("x,y,z\n" + "".join(
                f"{i * 0.5},0.1,0.5\n" for i in range(len(ids))))
            # Omit the official test PNG. A validation run must never open it.
            for i, stem in enumerate(ids[:-1]):
                Image.fromarray(np.full((90, 360), 20 + i, dtype=np.uint8)).save(spectra / (stem + ".png"))

            driver = """
import os, runpy, sys
from pathlib import Path
from unittest.mock import patch
import scene
import torch
from utils.pinn_loss import HelmholtzPINNLoss

original = scene.read_split_indices
original_scene = scene.Scene.__init__
original_loss = HelmholtzPINNLoss.forward
def capture_scene(self, *args, **kwargs):
    original_scene(self, *args, **kwargs)
    global training_scene
    training_scene = self

def check_anchor(self, *args, **kwargs):
    tx = kwargs["source_pos"].detach()
    xyz = training_scene.gaussians.get_xyz.detach()
    expected = self.amp_target * max(float((xyz - tx).norm(dim=-1).median()), 1e-6)
    assert self.farfield_const == expected, (self.farfield_const, expected)
    assert any(torch.equal(tx.cpu(), torch.tensor(row, dtype=tx.dtype))
               for row in training_scene.train_set.tx_pos)
    return original_loss(self, *args, **kwargs)

def ordered(*args):
    fit, val = original(*args)
    if os.environ['REVERSE_EVAL'] == 'yes':
        val = val[::-1].copy()
    return fit, val
with (patch.object(scene, 'read_split_indices', ordered),
      patch.object(scene.Scene, '__init__', capture_scene),
      patch.object(HelmholtzPINNLoss, 'forward', check_anchor)):
    runpy.run_path(sys.argv.pop(1), run_name='__main__')
"""
            anchors = []
            for order in ("no", "yes"):
                work = root / order
                work.mkdir()
                env = dict(os.environ, PYTHONPATH=str(ROOT), RFID_WORKERS="0",
                           REVERSE_EVAL=order, MPLBACKEND="Agg")
                command = [sys.executable, "-c", driver, str(ROOT / "train.py"),
                           "--gpu", "0", "--disable_viewer", "--dataset_type", "rfid",
                           "--datadir", str(data), "--model_path", "model", "--results_json", "result.json",
                           "--seed", "0",
                           "--iterations", "4", "--eval_iterations", "2", "4",
                           "--pinn_start_iter", "3", "--pinn_warmup_iters", "1",
                           "--init_num_points", "256", "--pinn_subsample_n", "96"]
                result = subprocess.run(command, cwd=work, env=env, capture_output=True, text=True,
                                        timeout=180)
                self.assertEqual(result.returncode, 0, result.stderr[-4000:])
                meta = json.loads((work / "result.json").read_text())
                self.assertEqual(meta["eval_split"], "validation")
                self.assertEqual(set(meta["trajectory"]), {"2", "4"})
                self.assertEqual(meta["pinn_steps_done"], 1)
                anchor = meta["adaptive_wavenumber"]["farfield_const"]
                self.assertGreater(anchor, 0)
                anchors.append(anchor)
            self.assertAlmostEqual(*anchors, places=6)
