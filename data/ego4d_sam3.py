import logging
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as T
from PIL import Image
from torch.utils.data import Dataset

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
        grace_vocabulary_type: Literal["standard", "full"] = "standard",
        **kwargs,
    ):
        """
        Parameters
        ----------
        root : str
            Path to the root directory containing the `benchmark` and `clips` folders (e.g., `grace_data/ego4d`).
        transforms : callable, optional
            Transform pipeline applied to each RGB frame (typically `backbone.preprocess`).
        grid : int
            Number of patches per spatial side (`grid x grid` total patches) matching the ViT token grid
            (e.g., 32 for 448x448 inputs with patch_size=14).
        patch_size : int
            Side length in pixels of each Vision Transformer patch.
        grace_vocabulary_type : {"standard", "full"}, default="standard"
            Vocabulary split used to load the corresponding SAM 3 ground-truth CSV and mask files.

        """
        self.root = Path(root)
        folders = [item.name for item in self.root.iterdir() if item.is_dir()]

        if "benchmark" not in folders:
            raise FileNotFoundError(
                f"There isn't a folder containing the benchmark in the path: {self.root}. Be sure to run the script to generate the benchmark for ego4d with sam3"
            )
        if "clips" not in folders:
            raise FileNotFoundError(
                f"There isn't a folder containing the clips in the path: {self.root}. Be sure to run the script to generate the benchmark for ego4d with sam3"
            )

        # Usually we always have a transforms function given by the backbone.
        # If that's not the case here it simply concatenates a series of transformations using T.Compose().
        # E.g if we have T.Compose([func1, func2, ..., funcn]) here is what it happens: x --> func1 --> func2 --> ... --> funcn
        # The transformations inside T.Compose are:
        # - ToImage(): it converts a PIL.Image into a torch.Tensor reordeing the axes from [H,W,C] to the pytorch
        #   standard [C (in our case (RGB), C = 3),H,W]
        # - ToDtype(): it converts the dtype of the torch.Tensor from uint8 to float32 in this case and then it scales them
        #   using scale=True. This isntructs PyTorch to rescale the pixel values from [0,255] to [0.0, 1.0]
        self.transforms = (
            transforms
            if transforms is not None
            else T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True)])
        )

        self.grid = grid
        self.patch_size = patch_size
        self.grace_vocabulary_type = grace_vocabulary_type
        self.path_ego4d_sam_gt_csv = (
            self.root / "benchmark" / f"ego4d_sam3_gt_{grace_vocabulary_type}.csv"
        )

        df = pd.read_csv(self.path_ego4d_sam_gt_csv, sep=",", usecols=range(6))
        self.classes = list(sorted(df["object_name"].unique()))
        self.unique_id_samples = list(sorted(df["id_sample"].unique()))
        
        # This is a dictionary where
        # - keys are the uid_samples
        # - values are subdataframes containing all the info regarding the respective uid_sample

        # Remember that the dataframe has the following columns:
        # | id_sample | frame_idx | object_name | object_id | is_present | confidence | 
        self.samples_info = {
            uid_sample: group for uid_sample, group in df.groupby("id_sample")
        }

        # Fail-fast check across all clips before starting GPU evaluation
        self._verify_dataset_integrity()

    def _verify_dataset_integrity(self) -> None:
        """
        Verify that OpenCV extracted frames, CSV annotations, and SAM3 .npz files match in length.
        """
        sam_masks_dir = (
            self.root / "benchmark" / f"sam3_gt_masks_{self.grace_vocabulary_type}"
        )
        for id_sample in self.unique_id_samples:
            uid_video, clip_name = str(id_sample).split(":")
            clip_path = self.root / "clips" / uid_video / clip_name
            img_paths = sorted(clip_path.glob("*.jpg"))
            n_imgs = len(img_paths)

            clip_df = self.samples_info[id_sample]
            n_csv_frames = clip_df["frame_idx"].nunique()
            if n_imgs != n_csv_frames:
                raise ValueError(
                    f"[{id_sample}] Frame count mismatch between OpenCV images ({n_imgs}) and CSV ({n_csv_frames})."
                )

            # Here we are iterating over the unique object names
            for concept in clip_df["object_name"].unique():
                # Each (clip, concept) pair has a dedicated .npz archive storing per-frame masks
                npz_path = sam_masks_dir / f"{uid_video}_{clip_name}_{concept}.npz"
                if not npz_path.exists():
                    raise FileNotFoundError(f"Missing SAM3 mask file: {npz_path}")
                
                with np.load(npz_path) as npz_data:
                    # Keys are named "frame_<t>". Extract all integer frame indices <t> present in the archive
                    npz_indices = [
                        int(k.split("_")[1])
                        for k in npz_data.files
                        if k.startswith("frame_")
                    ]
                    # Since frame indices are 0-based, the highest index must be strictly less than n_imgs.
                    # If max(npz_indices) >= n_imgs, SAM3 processed more frames than OpenCV extracted.
                    if npz_indices and max(npz_indices) >= n_imgs:
                        raise ValueError(
                            f"[{id_sample} - {concept}] SAM3 .npz contains frame_{max(npz_indices)}, but OpenCV only extracted {n_imgs} frames."
                        )
                    if len(npz_data.files) != n_imgs:
                        logger.debug(
                            "[%s - %s] .npz has %d keys vs %d OpenCV frames (sparse non-empty frames).",
                            id_sample,
                            concept,
                            len(npz_data.files),
                            n_imgs,
                        )

    def _mask_to_patches(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Downsample a pixel-level binary mask to the Vision Transformer patch grid.

        The mask is first resized to the exact ViT input resolution (`grid * patch_size`)
        using nearest-neighbor interpolation, then average-pooled over non-overlapping
        `patch_size x patch_size` windows to compute the foreground pixel fraction per patch.
        Any patch containing at least one foreground pixel is marked as True.

        Parameters
        ----------
        mask : torch.Tensor
            2D boolean tensor of shape `[H, W]` representing the merged pixel-level
            ground-truth mask for a single frame and concept.

        Returns
        -------
        torch.Tensor
            2D boolean tensor of shape `[grid, grid]` where `True` indicates that the
            corresponding ViT patch overlaps with the target object.
        """
        # mask: bool tensor of shape [H, W]
        side = self.grid * self.patch_size
        # Resize expects [N, C, H, W]
        resized = T.functional.resize(
            mask.unsqueeze(0).unsqueeze(0).to(torch.uint8),
            size=[side, side],
            interpolation=T.InterpolationMode.NEAREST,
        ).float()  # [1, 1, side, side]

        # Fraction of foreground pixels inside each (patch_size x patch_size) patch -> [grid, grid]
        patch_coverage = (
            F.avg_pool2d(resized, kernel_size=self.patch_size, stride=self.patch_size)
            .squeeze(0)
            .squeeze(0)
        )
        return patch_coverage > 0.0

    @staticmethod
    def collate_fn(batch: list) -> tuple:
        """
        This function allows to batch several videos into a tensor.
        Since every video might have a different number of frames, this function gets the maximum length of a clip inside the batch
        and pads the rest of the tensors.

        When iterating over the DataLoader, the pipeline is the following: pytorch extracts B indices from the dataset, calls the
        custom __getitem__ function and finally assembles everything using the collate function.

        In conclusion, the parameter batch is a list (not a tensor because each element might have different dimensions) of B (batch size)
        items retrieved from the __getitem__ function. Every element of the list is a tupel containing:
        - a tensor with shape [T (num frames), 3 (RGB), H, W]
        - a dict(concept_name, mask) representing the labels
        - a list containing the name of the concepts present in the clip
        """
        images_list = [tuples[0] for tuples in batch]
        labels_list = [tuples[1] for tuples in batch]
        concepts_list = [tuples[2] for tuples in batch]

        # Here we get the number of the frames of the longest clip
        max_n_frames = 0
        for tensor_image in images_list:
            n_frames_i_video = tensor_image.shape[0]
            if n_frames_i_video > max_n_frames:
                max_n_frames = n_frames_i_video

        batch_size = len(batch)
        _, n_channels, height, width = images_list[0].shape

        # We allocate a tensor of shape [B, max(frames), 3, H, W]
        padded_images = torch.zeros(
            (batch_size, max_n_frames, n_channels, height, width),
            dtype=images_list[0].dtype,
            device=images_list[0].device,
        )

        # We allocate a tensor of shape [B, max(frames)] to instruct when elements are being padded
        valid_mask = torch.full(
            (batch_size, max_n_frames),
            fill_value=False,
            dtype=torch.bool,
            device=images_list[0].device,
        )

        for b, tensor_image in enumerate(images_list):
            t_len = tensor_image.shape[0]
            padded_images[b, :t_len] = tensor_image
            valid_mask[b, :t_len] = True # Hence, padded elements are False

        return padded_images, valid_mask, labels_list, concepts_list

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], list[str]]:
        """
        Load all RGB frames and patch-level SAM 3 ground-truth masks for a single video clip.

        Parameters
        ----------
        idx : int
            Index of the clip inside `self.unique_id_samples`.

        Returns
        -------
        tuple[torch.Tensor, dict[str, torch.Tensor], list[str]]
            - `tensor_images`: stacked frame tensor of shape `[T, 3, H, W]`.
            - `labels`: dict [concept_name, mask] mapping from each concept name present in the clip to its boolean patch mask `[T, grid, grid]`.
            - `concepts_present`: list of unique object/concept names annotated in the clip.
        """
        id_sample = str(self.unique_id_samples[idx])
        clip_df = self.samples_info[id_sample]

        concepts_present = clip_df["object_name"].unique().tolist()

        uid_video, clip_name = id_sample.split(":")
        clip_path = self.root / "clips" / uid_video / clip_name
        sam_object_masks_path_folder = (
            self.root / "benchmark" / f"sam3_gt_masks_{self.grace_vocabulary_type}"
        )

        if not clip_path.exists():
            raise FileNotFoundError(f"There is no such folder: {clip_path}")
        if not sam_object_masks_path_folder.exists():
            raise FileNotFoundError(
                f"There is no such folder: {sam_object_masks_path_folder}"
            )

        img_paths = sorted(clip_path.glob("*.jpg"))
        tensor_images = torch.stack(
            [
                self.transforms(Image.open(img_path).convert("RGB"))
                for img_path in img_paths
            ],
            dim=0,
        )
        num_opencv_frames = tensor_images.shape[0]

        labels: dict[str, torch.Tensor] = {}
        for concept in concepts_present:
            concept_patch_masks = torch.zeros(
                (num_opencv_frames, self.grid, self.grid), dtype=torch.bool
            )
            object_mask_path = (
                sam_object_masks_path_folder / f"{uid_video}_{clip_name}_{concept}.npz"
            )

            if not object_mask_path.exists():
                raise FileNotFoundError(f"There is no such file: {object_mask_path}")

            with np.load(object_mask_path) as npz_data:
                if len(npz_data.files) > num_opencv_frames:
                    raise ValueError(
                        f"[{id_sample} - {concept}] .npz has more frames ({len(npz_data.files)}) than tensor_images ({num_opencv_frames})."
                    )
                for t in range(num_opencv_frames):
                    key = f"frame_{t}"
                    if key in npz_data:
                        # This is very important.
                        # Multiple instances of the same object class may appear in a single frame.
                        # npz_data[key] has shape [N_instances, H, W]; calling .any(axis=0) merges all
                        # instance masks into a single [H, W] boolean mask for that concept.
                        # Example (2x2 frame with two hands in the bottom-left and bottom-right pixels):
                        #   left_hand  = [[0, 0], [1, 0]]
                        #   right_hand = [[0, 0], [0, 1]]
                        #   stacked    = [[[0, 0], [1, 0]], [[0, 0], [0, 1]]]  -> shape [2, 2, 2]
                        #   merged_mask = stacked.any(axis=0) -> [[0, 0], [1, 1]] -> shape [2, 2]
                        # This works seamlessly even when only a single instance is present (N_instances = 1).
                        merged_mask = torch.from_numpy(npz_data[key].any(axis=0))
                        concept_patch_masks[t] = self._mask_to_patches(merged_mask)

            assert tensor_images.shape[0] == concept_patch_masks.shape[0], (
                f"[{id_sample} - {concept}] Tensor frame mismatch: images={tensor_images.shape[0]} vs masks={concept_patch_masks.shape[0]}"
            )
            labels[concept] = concept_patch_masks

        return tensor_images, labels, concepts_present

    def __len__(self) -> int:
        return len(self.unique_id_samples)

    def labels(self) -> list[str]:
        return self.classes