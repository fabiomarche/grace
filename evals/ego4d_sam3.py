import json
import logging
import os

import hydra
import omegaconf
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from models.backbones.tipsv2 import TIPSv2Backbone
from models.checkpoint import load_checkpoint
from models.grace import Grace
from utils.entrypoint import log_banner
import torch.nn.functional as F

logger = logging.getLogger(__name__)


@torch.no_grad()
def class_aps(scores: torch.Tensor, gt: torch.Tensor, num_classes: int) -> dict[int, torch.Tensor]:
    """Average precision of ranking one image's patches by each concept's score, for each class
    present in the image.

    The patches are sorted once, over all concepts together: ties between patches are frequent,
    since most concepts get a ~0 weight, so redoing the sort per class or per concept would change
    the order of tied patches, and the APs.

    Parameters
    ----------
    scores : torch.Tensor
        `(num_patches, num_concepts)` scores
    gt : torch.Tensor
        `(num_patches, num_classes)` boolean mask (True if the class ci is present in the patch, False otherwise)
    num_classes : int
        number of classes

    Returns
    -------
    dict[int, torch.Tensor]
        for each class `ci` present in the image, the `(num_concepts,)` AP of each concept
    """
    # Sort patches along dim=0 (the patch axis) in descending order of activation score.
    # IMPORTANT: `order` has shape [P, num_concepts], where column `j` is the ranking of all P patches
    # from the highest-scoring patch to the lowest-scoring patch for concept `j`.
    order = torch.argsort(scores, dim=0, descending=True)
    ranks = torch.arange(1, scores.shape[0] + 1, device=scores.device, dtype=torch.float32).view(-1, 1)
    aps = {}
    for ci in range(num_classes):
        # Build the binary ground-truth vector `y` of shape [P,] for class `ci`:
        # `1.0` if the patch actually belongs to class `ci` in the GT, `0.0` otherwise.
        y = gt[:, ci].float()
        
        # Total number of actual ground-truth positive patches (TP + FN) in this frame
        n_pos = y.sum()
        if n_pos == 0:
            continue  # class absent from this image

        # Indexing 1D `y` [P,] with 2D `order` [P, num_concepts] produces `y_sorted` [P, num_concepts],
        # where `y_sorted[r, j] = y[order[r, j]]` (i.e., GT labels sorted by concept `j`'s confidence).
        y_sorted = y[order]
        
        # Incremental Precision at every rank `r` (1..P) for all concepts simultaneously:
        # `cumsum(y_sorted)` counts how many true positive patches appear in the top-`r` patches.
        precision = torch.cumsum(y_sorted, dim=0) / ranks

        # Exact Area Under the Precision-Recall Curve (AUC-PR):
        # Recall increases by `1 / n_pos` only at ranks where `y_sorted == 1`. Summing `precision`
        # at those positive ranks and dividing by `n_pos` gives the exact non-interpolated AP.
        #
        # --- Toy Example (P = 4 patches, num_concepts = 2: c0="dog", c1="car") ---
        # `scores` [4, 2] (rows = patches p0..p3, cols = concepts c0, c1):
        #        c0   c1
        #   p0: [0.1, 0.9]
        #   p1: [0.8, 0.2]
        #   p2: [0.4, 0.7]
        #   p3: [0.9, 0.1]
        #
        # 1. `order = torch.argsort(scores, dim=0, descending=True)` -> shape [4, 2]
        #    (each column is sorted top-to-bottom independently):
        #            c0  c1
        #    rank 1: [3,  0]  (scores: 0.9 for c0, 0.9 for c1)
        #    rank 2: [1,  2]  (scores: 0.8 for c0, 0.7 for c1)
        #    rank 3: [2,  1]  (scores: 0.4 for c0, 0.2 for c1)
        #    rank 4: [0,  3]  (scores: 0.1 for c0, 0.1 for c1)
        #
        # 2. Suppose for class `ci` ("dog"), GT `y` = [0, 1, 0, 1] (p1 and p3 are "dog" -> n_pos = 2).
        #
        # 3. `y_sorted = y[order]` -> shape [4, 2]:
        #            c0  c1
        #    rank 1: [1,  0]  ([y[3], y[0]])
        #    rank 2: [1,  0]  ([y[1], y[2]])
        #    rank 3: [0,  1]  ([y[2], y[1]])
        #    rank 4: [0,  1]  ([y[0], y[3]])
        #
        # 4. `precision = cumsum(y_sorted, dim=0) / ranks` (ranks shape [4, 1] = [[1],[2],[3],[4]]):
        #            c0     c1
        #    rank 1: [1.000, 0.000]  ([1/1, 0/1])
        #    rank 2: [1.000, 0.000]  ([2/2, 0/2])
        #    rank 3: [0.667, 0.333]  ([2/3, 1/3])
        #    rank 4: [0.500, 0.500]  ([2/4, 2/4])
        #
        # 5. `aps[ci] = (precision * y_sorted).sum(dim=0) / n_pos` -> shape [2,]:
        #    c0 AP = (1.000*1 + 1.000*1 + 0.667*0 + 0.500*0) / 2 = 1.0000
        #    c1 AP = (0.000*0 + 0.000*0 + 0.333*1 + 0.500*1) / 2 = 0.4167

        aps[ci] = (precision * y_sorted).sum(dim=0) / n_pos
    return aps


@torch.no_grad()
def _extract_video_patch_features(
    backbone: TIPSv2Backbone,
    padded_images: torch.Tensor,
    valid_mask: torch.Tensor,
    device: torch.device,
    chunk_size: int = 16,
) -> torch.Tensor:
    """Extract spatial patch embeddings for all non-padded frames of a video batch.

    Flattens only the valid frames selected by `valid_mask` so no compute is wasted on
    right-padded frames, forwards them through the vision backbone in mini-chunks under
    `bfloat16` autocast to bound peak VRAM usage, and scatters the resulting patch tokens
    back into a dense `(batch_size, max_frames, num_patches, feat_dim)` tensor on `device`.

    Parameters
    ----------
    backbone : TIPSv2Backbone
        Frozen vision encoder used to extract per-frame spatial patch tokens.
    padded_images : torch.Tensor
        Batch of temporally padded RGB video clips of shape `(batch_size, max_frames, 3, H, W)`.
    valid_mask : torch.Tensor
        Boolean mask of shape `(batch_size, max_frames)` indicating real frames (`True`)
        versus right-padded frame slots (`False`).
    device : torch.device
        Target device (typically a CUDA GPU) where backbone inference runs and the output
        feature tensor is allocated.
    chunk_size : int
        Maximum number of valid frames processed simultaneously in a single backbone forward
        pass to avoid self-attention memory spikes on long clips.

    Returns
    -------
    torch.Tensor
        Patch-level visual features of shape `(batch_size, max_frames, num_patches, feat_dim)`
        on `device` (with zero-filled vectors at padded positions).
    """

    batch_size, max_frames = valid_mask.shape
    valid_frames = padded_images[valid_mask]  # [N_valid, 3, H, W]
    n_valid = valid_frames.shape[0]

    grid_h = grid_w = 0
    valid_patch_features: torch.Tensor | None = None
    # The idea is to elaborate chunks of frames and then merging them into the buffer of shape [n_valid, P, D]
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        chunk = valid_frames[start:end].to(device, non_blocking=True) # [chunk size, 3, H, W]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, patch_tokens = backbone.encode_image(chunk, return_patches=True) # [chunk size, grid_H, grid_W, D]
        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["patch_tokens"]
        elif isinstance(patch_tokens, tuple):
            patch_tokens = patch_tokens[-1]

        grid_h, grid_w = patch_tokens.shape[1], patch_tokens.shape[2]
        patch_tokens = patch_tokens.reshape(chunk.shape[0], -1, patch_tokens.shape[-1]) # [chunk size, P, D], where P (num patches) = grid_H * grid_W
        if valid_patch_features is None:
            num_patches, feat_dim = patch_tokens.shape[1], patch_tokens.shape[2]
            valid_patch_features = torch.empty(
                (n_valid, num_patches, feat_dim),# [n_valid, P,  D]-> buffer for all valid frames
                dtype=patch_tokens.dtype,
                device=device,
            )
        valid_patch_features[start:end] = patch_tokens # It fills slice by slice the buffer

    assert valid_patch_features is not None
    num_patches, feat_dim = valid_patch_features.shape[1], valid_patch_features.shape[2]
    visual_features = torch.zeros(
        (batch_size, max_frames, num_patches, feat_dim), # [B, max_frames, P, D]
        dtype=valid_patch_features.dtype,
        device=device,
    )
    visual_features[valid_mask.to(device)] = valid_patch_features # So here we are back to the padded tensor. In simpler words we scatter all n_valid frames back whereas padded slots stay 0
    return visual_features, (grid_h, grid_w)

@torch.no_grad()
def eval_ego4d_sam(
    backbone: TIPSv2Backbone,
    model: Grace,
    loader: DataLoader,
    device: torch.device,
    max_clips: int | None = None,
    backbone_chunk_size: int = 16,
    debug_clip_idx: int | None = None,
) -> tuple[float, dict, dict]:
    """Evaluate GRACE concept localization on the Ego4D-SAM3 video benchmark.

    For each batch of video clips, extracts patch embeddings via `_extract_video_patch_features`
    and streams them frame-by-frame through `model.encode_video`. At every valid timestep `t`,
    the `accumulate_step_aps` callback computes per-class Average Precision (AP) across all
    vocabulary concepts directly on GPU without materializing or copying full video score tensors.
    Finally, each ground-truth class is matched to the single latent concept achieving the
    highest mean AP across all frames in which that class appears.

    Parameters
    ----------
    backbone : TIPSv2Backbone
        Frozen vision backbone used to extract spatial patch representations.
    model : Grace
        Pre-trained GRACE model (optionally configured with temporal eligibility traces)
        set to evaluation mode.
    loader : DataLoader
        DataLoader yielding `(padded_images, valid_mask, labels_list, concepts_list)` batches
        from `EGO4DSAMDataset`.
    device : torch.device
        Target device used for feature extraction, temporal GRACE inference, and AP accumulation.
    max_clips : int, optional
        Optional cap on the total number of video clips to evaluate (useful for fast sanity
        checks). If `None`, evaluates the entire dataset.
    backbone_chunk_size : int
        Number of valid frames forwarded at once through `backbone.encode_image` inside
        `_extract_video_patch_features`.
    debug_clip: int, optional
        Necessary to see how the traces work frame by frame

    Returns
    -------
    tuple[float, dict]
        - `mean_ap`: Mean Average Precision (mAP) averaged across all active ground-truth classes.
        - `details`: Dictionary keyed by `class_name`, containing `best_concept`,
          `best_concept_idx`, `ap`, `top5_concepts`, and `num_frames` evaluated.
        - `clip_debug_details`: Dictionary keyed by `class_name`, containing ap for each frame
    """
    
    model.eval()
    classes = loader.dataset.labels() # unique object names
    class_to_idx = {name: idx for idx, name in enumerate(classes)}
    num_classes = len(classes)
    num_concepts = len(model.text_concepts)

    ap_sums = torch.zeros((num_classes, num_concepts), device=device, dtype=torch.float32)
    ap_counts = torch.zeros(num_classes, device=device, dtype=torch.long)

    # If debug_clip_idx == -1, auto-select the first clip containing both "hand" and "phone"
    resolved_debug_clip_idx: int | None = None if debug_clip_idx == -1 else debug_clip_idx
    clip_step_records: dict[int, list[tuple[int, torch.Tensor]]] = {}

    clips_processed = 0
    for padded_images, valid_mask, labels_list, concepts_list in tqdm(loader, desc="Evaluating Ego4D-SAM3"):
        if max_clips is not None and clips_processed >= max_clips:
            break

        # Trim the current batch if `max_clips` falls mid-batch
        if max_clips is not None and clips_processed + padded_images.shape[0] > max_clips:
            rem = max_clips - clips_processed
            padded_images = padded_images[:rem]
            valid_mask = valid_mask[:rem]
            labels_list = labels_list[:rem]
            concepts_list = concepts_list[:rem]
            
            # we compute the maximum number of frames of the remaining clips only
            trimmed_max_frames = int(valid_mask.sum(dim=1).max().item())
            
            # we slice the tensors to be more efficient
            padded_images = padded_images[:, :trimmed_max_frames]
            valid_mask = valid_mask[:, :trimmed_max_frames]

        batch_size = padded_images.shape[0]
        valid_mask_dev = valid_mask.to(device, non_blocking=True)

        # Auto-pick the first clip containing at least one dynamic target object (fallback to clip 0)
        if debug_clip_idx == -1 and resolved_debug_clip_idx is None:
            preferred = {"hand", "phone", "bag"}
            for b in range(batch_size):
                if preferred & set(concepts_list[b]):
                    resolved_debug_clip_idx = clips_processed + b
                    logger.info(
                        "Auto-selected clip %d (classes: %s) for temporal debug.",
                        resolved_debug_clip_idx,
                        concepts_list[b],
                    )
                    break
            if resolved_debug_clip_idx is None:
                resolved_debug_clip_idx = clips_processed
                logger.info(
                    "Fallback: selected clip %d (classes: %s) for temporal debug.",
                    resolved_debug_clip_idx,
                    concepts_list[0],
                )

        # Extract visual features for all real frames in mini-chunks -> [B, T_max, P, D]
        visual_features, (grid_h, grid_w) = _extract_video_patch_features(
            backbone=backbone,
            padded_images=padded_images,
            valid_mask=valid_mask,
            device=device,
            chunk_size=backbone_chunk_size,
        )

        # Pre-load GT masks onto GPU and align their spatial grid to the backbone's (grid_h, grid_w)
        def _align_mask_grid(mask: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
            mask_gpu = mask.to(device, non_blocking=True)
            if mask_gpu.shape[1:] != target_hw:
                mask_gpu = F.interpolate(
                    mask_gpu.float().unsqueeze(1),
                    size=target_hw,
                    mode="nearest",
                ).squeeze(1).bool()
            return mask_gpu

        # Pre-load GT masks for the batch onto GPU once
        batch_masks = [
            {c: _align_mask_grid(labels_list[b][c], (grid_h, grid_w)) for c in concepts_list[b]}
            for b in range(batch_size)
        ]

        def accumulate_step_aps(t: int, _rec_features: torch.Tensor, scores_t: torch.Tensor) -> None:
            """
            Callback executed by `model.encode_video` at every timestep `t` (from 0 to max_frames - 1).
            Instead of storing all concept activations for the whole video in VRAM and copying them
            back to CPU, we compute and accumulate Average Precision (AP) on the fly directly on GPU.
            Shapes passed to this callback at step `t`:
            - _rec_features : [B, P, D] (reconstructed patch embeddings)
            - scores_t      : [B, P, num_concepts] (concept activation scores for each patch at frame t)
            """
            
            for b in range(batch_size):
                # Remember that `valid_mask` has shape [B, max_frames].
                # If `valid_mask[b, t]` is False, clip `b` is shorter than `t + 1` frames and this
                # timestep is just right-padding -> skip it.
                if not valid_mask[b, t]:
                    continue

                # Retrieve the list of ground-truth object/concept names annotated in clip `b`
                clip_concepts = concepts_list[b]
                if not clip_concepts:
                    continue

                # `batch_masks` is a list of B dictionaries (one per clip in the batch).
                # `clip_masks` is a dict mapping each concept name in clip `b` to its boolean patch mask
                # of shape [T_b, grid_h, grid_w], where T_b is the number of real frames in clip `b`
                # (e.g., {"bag": Tensor[151, 32, 32], "hand": Tensor[151, 32, 32]}).
                clip_masks = batch_masks[b]

                # Since a frame might contain several objects and since two objects might be inside the same patch we create
                # a buffer for the ground truth of shape [grid_h, grid_w, num_classes], where num_classes is the number of unique(concept_names)
                # Therefore if we suppose a scene with two objects in the same patch this solution works. In ade20k this was different because every pixel
                # has a single ground truth label
                gt_frame = torch.zeros((grid_h * grid_w, num_classes), dtype=torch.bool, device=device)
                for concept in clip_concepts:
                    ci = class_to_idx[concept]
                    
                    # Remember: clip_masks is a dict(concept_name (str): mask (tensor))
                    # The mask is already multi-instance agnositc (go watch the dataset module: the '.any()' comment)
                    # Therefore calling clip_masks[concept][t] we are taking the ground truth mask for that concept.
                    gt_frame[clip_masks[concept][t].reshape(-1), ci] = True

                # Flatten `gt_frame` from [grid_h, grid_w, num_classes] -> [P, num_classes]
                frame_aps = class_aps(scores_t[b], gt_frame, num_classes)
                global_clip_idx = clips_processed + b

                for ci, ap_vec in frame_aps.items():
                    # `ap_counts[ci]` tracks only the frames where class `ci` actually appeared
                    ap_sums[ci] += ap_vec
                    ap_counts[ci] += 1

                    # Store per-frame AP vectors on CPU only for the target debug clip
                    if resolved_debug_clip_idx is not None and global_clip_idx == resolved_debug_clip_idx:
                        clip_step_records.setdefault(ci, []).append((t, ap_vec.detach().cpu()))

        # 2 & 3. Run GRACE temporally and evaluate AP directly on GPU at each step (zero PCIe copies)
        model.encode_video(
            visual_features=visual_features,
            valid_mask=valid_mask_dev,
            return_features=False,
            return_weights=False,
            on_step=accumulate_step_aps,
        )

        clips_processed += batch_size
        del visual_features, batch_masks

    details = {}
    valid_best_aps = []
    for ci, class_name in enumerate(classes):
        count = int(ap_counts[ci].item())
        if count == 0:
            continue
        mean_aps = ap_sums[ci] / count
        best_concept_idx = int(torch.argmax(mean_aps).item())
        best_ap = float(mean_aps[best_concept_idx].item())
        valid_best_aps.append(best_ap)
        top5_vals, top5_idx = torch.topk(mean_aps, k=5)
        details[class_name] = {
            "best_concept": model.text_concepts[best_concept_idx],
            "best_concept_idx": best_concept_idx,
            "ap": round(best_ap, 6),
            "top5_concepts": [
                {"concept": model.text_concepts[i], "ap": round(v, 6)}
                for i, v in zip(top5_idx.tolist(), top5_vals.tolist())
            ],
            "num_frames": count,
        }

    # Build the compact per-frame JSON dictionary for the debug clip
    clip_debug_details = {}
    if resolved_debug_clip_idx is not None:
        for ci, records in clip_step_records.items():
            class_name = classes[ci]
            if class_name not in details:
                continue
            best_idx = details[class_name]["best_concept_idx"]
            clip_debug_details[class_name] = {
                "clip_idx": resolved_debug_clip_idx,
                "best_concept": details[class_name]["best_concept"],
                "frames": [t for t, _ in records],
                "frame_aps": [round(float(ap_vec[best_idx].item()), 6) for _, ap_vec in records],
            }

    mean_ap = float(sum(valid_best_aps) / len(valid_best_aps)) if valid_best_aps else 0.0
    logger.info("Ego4D-SAM3 mAP (across %d active classes): %.4f", len(valid_best_aps), mean_ap)
    return mean_ap, details, clip_debug_details


@hydra.main(config_path="../configs/experiments/grace", config_name="ego4d_sam3", version_base=None)
def main(cfg: omegaconf.DictConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log_banner(logger)

    backbone = hydra.utils.instantiate(cfg.backbone).to(device).eval()
    model = load_checkpoint(cfg.resume_from, device, **cfg.get("traces", {}))

    dataset = hydra.utils.instantiate(cfg.dataset, transforms=backbone.preprocess)

    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        collate_fn=getattr(dataset, "collate_fn", None),
    )

    _, details, clip_debug_details = eval_ego4d_sam(
        backbone=backbone,
        model=model,
        loader=loader,
        device=device,
        max_clips=cfg.get("max_clips", None),
        backbone_chunk_size=cfg.get("backbone_chunk_size", 16),
        debug_clip_idx=cfg.get("debug_clip_idx", None),
    )

    # Save the class -> concept matching next to the run's logs.
    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    with open(os.path.join(output_dir, "latent_class_mapping.json"), "w", encoding="utf-8") as f:
        json.dump(details, f, indent=4)

    if cfg.get("debug_clip_idx", None) is not None:
        debug_path = os.path.join(output_dir, "clip_trace_debug.json")
        with open(debug_path, "w", encoding="utf-8") as f:
            json.dump(clip_debug_details, f, indent=4)
        logger.info(
            "Saved temporal clip trace debug data (%d classes) to %s",
            len(clip_debug_details),
            debug_path,
        )
    
    logger.info("Saved the class-to-concept matching to %s", os.path.join(output_dir, "latent_class_mapping.json"))

    logger.info("All done!")


if __name__ == "__main__":
    main()