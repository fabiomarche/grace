import logging
import os
from pathlib import Path
from typing import Literal
import numpy as np
import torch
import torchvision.transforms.v2 as T
from PIL import Image
from torch.utils.data import Dataset
import pandas as pd
import torch.nn.functional as F


logger = logging.getLogger(__name__)

"""
The root must be grace_data/ego4d
"""

class EGO4DSAMDataset(Dataset):

    def __init__(
        self,
        root: str,
        transforms=None,
        grid: int = 32,
        patch_size: int = 14,
        grace_vocabulary_type: Literal["standard", "full"] ="standard",
        **kwargs
    ):
        
        self.root = Path(root)
        folders = [item.name for item in self.root.iterdir() if item.is_dir()]
        
        if not "benchmark" in folders:
            raise FileNotFoundError(f"There isn't a folder containing the benchmark in the path: {self.root}. Be sure to run the script to generate the benchmark for ego4d with sam3")
        if not "clips" in folders:
            raise FileNotFoundError(f"There isn't a folder containing the clips in the path: {self.root}. Be sure to run the script to generate the benchmark for ego4d with sam3")

        self.transforms = transforms if transforms is not None else T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True)])
        self.grid = grid
        self.patch_size = patch_size
        self.grace_vocabulary_type = grace_vocabulary_type
        self.path_ego4d_sam_gt_csv = self.root / "benchmark" / f"ego4d_sam3_gt_{grace_vocabulary_type}.csv"

        df = pd.read_csv(self.path_ego4d_sam_gt_csv, sep=",", usecols=range(6))
        self.classes = list(sorted(df["object_name"].unique()))
        self.unique_id_samples = list(sorted(df["id_sample"].unique()))
        self.samples_info = {uid_sample: group for uid_sample, group in df.groupby("id_sample")}

    def _mask_to_patches(self, mask: torch.Tensor) -> torch.Tensor:
        # mask: bool tensor of shape [H, W]
        side = self.grid * self.patch_size
        # Resize expects [N, C, H, W]
        resized = T.functional.resize(
            mask.unsqueeze(0).unsqueeze(0).to(torch.uint8),
            size=[side, side],
            interpolation=T.InterpolationMode.NEAREST,
        ).float()  # [1, 1, side, side]

        # Fraction of foreground pixels inside each (patch_size x patch_size) patch -> [grid, grid]
        patch_coverage = F.avg_pool2d(resized, kernel_size=self.patch_size, stride=self.patch_size).squeeze(0).squeeze(0)
        return patch_coverage > 0.0

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, list]:
        id_sample = str(self.unique_id_samples[idx])
        clip_df = self.samples_info[id_sample]

        num_frames = clip_df["frame_idx"].nunique()
        concepts_present = clip_df["object_name"].unique().tolist()
        
        uid_video, clip_name = id_sample.split(":")
        clip_path = self.root / "clips" / uid_video / clip_name
        sam_object_masks_path_folder = self.root / "benchmark" / f"sam3_gt_masks_{self.grace_vocabulary_type}"

        if not clip_path.exists():
            raise FileNotFoundError(f"There is no such folder: {clip_path}")
        if not sam_object_masks_path_folder.exists():
            raise FileNotFoundError(f"There is no such folder: {sam_object_masks_path_folder}")

        labels: dict[str, torch.Tensor] = {}
        for concept in concepts_present:
            concept_patch_masks = torch.zeros((num_frames, self.grid, self.grid), dtype=torch.bool)
            object_mask_path = sam_object_masks_path_folder / f"{uid_video}_{clip_name}_{concept}.npz"

            if not object_mask_path.exists():
                raise FileNotFoundError(f"There is no such file: {object_mask_path}")

            with np.load(object_mask_path) as npz_data:
                for t in range(num_frames):
                    key = f"frame_{t}"
                    if key in npz_data:
                        merged_mask = torch.from_numpy(npz_data[key].any(axis=0))
                        concept_patch_masks[t] = self._mask_to_patches(merged_mask)

            labels[concept] = concept_patch_masks

        tensor_images = torch.stack(
            [self.transforms(Image.open(img_path).convert("RGB")) for img_path in sorted(clip_path.glob("*.jpg"))],
            dim=0,
        )
        return tensor_images, labels, concepts_present
    
    def __len__(self) -> int:
        return len(self.unique_id_samples)

    def labels(self) -> list[str]:
        return self.classes

