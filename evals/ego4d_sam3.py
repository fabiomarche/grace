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
        `(num_patches,)` patch labels (0 = other, `ci + 1` = class `ci`)
    num_classes : int
        number of classes

    Returns
    -------
    dict[int, torch.Tensor]
        for each class `ci` present in the image, the `(num_concepts,)` AP of each concept
    """
    order = torch.argsort(scores, dim=0, descending=True)
    ranks = torch.arange(1, scores.shape[0] + 1, device=scores.device, dtype=torch.float32).view(-1, 1)
    aps = {}
    for ci in range(num_classes):
        y = (gt == ci + 1).float()
        n_pos = y.sum()
        if n_pos == 0:
            continue  # class absent from this image
        y_sorted = y[order]
        precision = torch.cumsum(y_sorted, dim=0) / ranks
        aps[ci] = (precision * y_sorted).sum(dim=0) / n_pos
    return aps


@torch.no_grad()
def eval_ego4d_sam(
    backbone: TIPSv2Backbone,
    model: Grace,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, dict]:
    model.eval()
    classes = loader.dataset.labels()
    class_to_idx = {name: idx for idx, name in enumerate(classes)}
    num_classes = len(classes)
    num_concepts = len(model.text_concepts)

    ap_sums = torch.zeros((num_classes, num_concepts), device=device, dtype=torch.float32)
    ap_counts = torch.zeros(num_classes, device=device, dtype=torch.long)

    for image_tensor, labels, concepts_present in tqdm(loader, desc="Evaluating Ego4D-SAM3"):
        # Reset eligibility traces at the beginning of each new video clip
        if hasattr(model, "reset_traces"):
            model.reset_traces()
        elif hasattr(model, "reset"):
            model.reset()

        # batch_size == 1 -> image_tensor has shape [1, T, 3, H, W]
        frames = image_tensor.squeeze(0)
        num_frames = frames.shape[0]

        # DataLoader default_collate wraps each string in a 1-tuple when batch_size == 1
        clip_concepts = [c[0] if isinstance(c, (list, tuple)) else c for c in concepts_present]
        clip_masks = {c: labels[c].squeeze(0).to(device, non_blocking=True) for c in clip_concepts}

        for t in range(num_frames):
            frame = frames[t].unsqueeze(0).to(device, non_blocking=True)

            patch_features = backbone(frame)
            if isinstance(patch_features, dict):
                patch_features = patch_features["patch_tokens"]
            elif isinstance(patch_features, tuple):
                patch_features = patch_features[-1]

            out = model(patch_features)
            if isinstance(out, dict):
                out = out["scores"]
            elif isinstance(out, tuple):
                out = out[0]
            scores = out.squeeze(0)  # [num_patches, num_concepts]

            # Build flattened patch ground-truth [num_patches] for frame t
            grid_h, grid_w = next(iter(clip_masks.values())).shape[1:]
            gt_frame = torch.zeros((grid_h, grid_w), dtype=torch.long, device=device)
            for concept in clip_concepts:
                ci = class_to_idx[concept]
                gt_frame[clip_masks[concept][t]] = ci + 1

            frame_aps = class_aps(scores, gt_frame.flatten(), num_classes)
            for ci, ap_vec in frame_aps.items():
                ap_sums[ci] += ap_vec
                ap_counts[ci] += 1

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
        details[class_name] = {
            "best_concept": model.text_concepts[best_concept_idx],
            "best_concept_idx": best_concept_idx,
            "ap": round(best_ap, 6),
            "num_frames": count,
        }

    mean_ap = float(sum(valid_best_aps) / len(valid_best_aps)) if valid_best_aps else 0.0
    logger.info("Ego4D-SAM3 mAP (across %d active classes): %.4f", len(valid_best_aps), mean_ap)
    return mean_ap, details


@hydra.main(config_path="../configs/experiments/grace", config_name="ego4d_sam3", version_base=None)
def main(cfg: omegaconf.DictConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log_banner(logger)

    backbone = hydra.utils.instantiate(cfg.backbone).to(device).eval()
    model = load_checkpoint(cfg.resume_from, device, **cfg.get("traces", {}))

    loader = DataLoader(
        hydra.utils.instantiate(cfg.dataset, transforms=backbone.preprocess),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    _, details = eval_ego4d_sam(backbone, model, loader, device)

    # Save the class -> concept matching next to the run's logs.
    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    with open(os.path.join(output_dir, "latent_class_mapping.json"), "w", encoding="utf-8") as f:
        json.dump(details, f, indent=4)
    logger.info("Saved the class-to-concept matching to %s", os.path.join(output_dir, "latent_class_mapping.json"))

    logger.info("All done!")


if __name__ == "__main__":
    main()