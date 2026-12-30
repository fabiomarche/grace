"""GRACE: interpretable CLIP-like model with a concepts bottleneck.

Visual features are projected onto a fixed bank of pretrained concept embeddings,
"highlighted" by a learned saliency score, and sparsified into a reconstruction
weight distribution. The visual features are then reconstructed as a weighted sum
of concept embeddings, and the whole model is trained with a mix of reconstruction,
concepts-disentanglement and regularization losses.
"""

import logging
from typing import Literal

import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import functional as F
import math

from models.base import InterpretableCLIP

logger = logging.getLogger(__name__)

# Above this many (batch^2 x num_concepts) elements, the concepts loss computes the pairwise JSD in
# chunks instead of materializing it (the video setting, 128^2 x 700, stays below it).
_MAX_PAIRWISE_ELEMENTS = 2**28
_JSD_CHUNK_ROWS = 32


def _jsd_rows(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence between each row of `p` (n, Z) and each row of `q` (B, Z), as (n, B);
    the same formula (and epsilons) as the unchunked branch of `Grace.concepts_loss`."""
    p, q = p[:, None], q[None, :]
    mixture = (0.5 * (p + q) + 1e-8).log()
    return 0.5 * ((p * (p + 1e-8).log() - p * mixture).sum(-1) + (q * (q + 1e-8).log() - q * mixture).sum(-1))


_jsd_rows_compiled = torch.compile(_jsd_rows, dynamic=False)


def _chunked_pairwise_jsd(weights: torch.Tensor) -> torch.Tensor:
    """(B, B) pairwise JSD of `weights` (B, Z), `_JSD_CHUNK_ROWS` rows at a time. Each chunk is a fused
    compiled kernel and is recomputed in the backward pass (activation checkpointing), so memory stays
    O(chunk x B x Z) instead of O(B^2 x Z)."""
    return torch.cat([torch.utils.checkpoint.checkpoint(_jsd_rows_compiled, weights[i : i + _JSD_CHUNK_ROWS], weights, use_reentrant=False) for i in range(0, weights.shape[0], _JSD_CHUNK_ROWS)])


ProjType = Literal["linear", "linear_nobias", "mlp", "identity", "ortholinear"]
ScoringActFunc = Literal["softplus", "tanh", "sigmoid", "identity"]


class SpatialTraceKernel(nn.Module):
    """
    2D depthwise spatial diffusion kernel over the `[H_grid, W_grid]` patch grid.

    Spreads patch-level eligibility traces to immediate spatial neighbors using either
    a radial exponential (`beta ** d`) or Gaussian (`exp(-d^2 / (2 * beta^2))`) profile,
    where `d` is the Euclidean distance in patch units from the kernel center.
    
    Note that each dimension of the kernl must be scaled to the actual dimension of a patch, 
    in other words: a 1x1 kernel is simply considering one patch only, whereas a 3x3 kernel 
    is considering 9 patches in total.

    The idea of the kernel is to mantain as they are the traces in the center of the kernel, 
    and smoothing them while they are going to the borders.

    To visualize it suppose to have a image of 4x4 patches. 
    On the left the 1x1 kernl case, whereas on the right the 3x3 kernel
    | --- | --- | --- | --- |                                       | --- | --- | --- | --- |                              
    |  K  |     |     |     |                                       |  K  |  K  |  K  |     |
    | --- | --- | --- | --- |                                       | --- | --- | --- | --- |
    |     |     |     |     |                                       |  K  |  K  |  K  |     |
    | --- | --- | --- | --- |                                       | --- | --- | --- | --- |
    |     |     |     |     |                                       |  K  |  K  |  K  |     |
    | --- | --- | --- | --- |                                       | --- | --- | --- | --- | 
    |     |     |     |     |                                       |     |     |     |     |
    | --- | --- | --- | --- |                                       | --- | --- | --- | --- | 
    
    With traces of shape [B, P, num_concepts], they will be updated by 
    being convolutioned by a kernel of dim [B, K, num_concept], where K < P and 
    K = kernel_dim and P = num_patches. 
    """
    def __init__(
        self,
        kernel_size: int = 1,
        k_type: Literal["gaussian", "exponential"] = "gaussian",
        beta: float = 0.5,
        normalize: bool = True,
    ):
        super().__init__()

        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"Kernel size must be a positive non-zero odd integer. Current kernel_size passed: {kernel_size}")
        if beta < 0:
            raise ValueError(f"beta must be non-negative, got {beta}.")
        
        self.kernel_size = kernel_size
        self.k_type = k_type
        self.beta = beta
        self.normalize = normalize

        # What we're doing here is the following. Suppose to have a kernel size of 5
        # - By doing kernel_size // 2 we're finding the center of it. Indeed, by thinking the kernel as a 5x5 matrix,
        #   5//2 = 2 --> the center is exactly at coordinates [2,2].
        # - Then we generate a 1D tensor going from [-2,2]. In other words, we can see our kernel as a 1D tensor,
        #   whose center is in coordinate 0. abs_distance will thus be [-2, -1, 0, 1, 2]
        # - Then we use .meshgrid() which creates a grid of coordinates specificed by the 1D tensors passed as input.
        #   In other words it creates two 5x5 matrices. The first one (xx) where [-2, -1, 0, 1, 2] is repetead over the rows,
        #   and yy where [-2, -1, 0, 1, 2] is repeated over the columns. by doing this we are able to vectorize the distance computation
        radius = self.kernel_size // 2
        abs_distances = torch.arange(-radius, radius + 1, dtype=torch.float32)
        xx, yy = torch.meshgrid(abs_distances, abs_distances, indexing="ij")
        dist_sq = xx**2 + yy**2

        if kernel_size == 1 or beta == 0.0:
            weights = (dist_sq == 0).float()
        elif k_type == "exponential":
            weights = beta ** torch.sqrt(dist_sq)
        else:
            weights = torch.exp(-dist_sq / (2.0 * (beta**2)))

        if normalize:
            weights = weights / weights.sum()

        # At this point 'weights' has shape [K,K] containing the weights
        # We reshape it as [1,1,K,K] and register it as a buffer, so PyTorch will put it in GPU when indicated
        self.register_buffer("kernel", weights.view(1,1,kernel_size, kernel_size), persistent=False)

    def forward(self, traces: torch.Tensor, patch_grid_hw: tuple[int, int] | None = None) -> torch.Tensor:
        """Apply spatial diffusion to `traces` of shape `[B, P, num_concepts]`."""
        if self.kernel_size == 1 or self.beta == 0.0:
            return traces

        batch_size, num_patches, num_concepts = traces.shape
        if patch_grid_hw is None:
            side = math.isqrt(num_patches)
            if side * side != num_patches:
                raise ValueError(f"Cannot infer square grid from num_patches={num_patches}; pass `patch_grid_hw=(H, W)` explicitly.")
            grid_h, grid_w = side, side
        else:
            grid_h, grid_w = patch_grid_hw
            if grid_h * grid_w != num_patches:
                raise ValueError(f"`patch_grid_hw={patch_grid_hw}` does not match `num_patches={num_patches}`.")

        # [B, P, num_concepts] -> [B, num_concepts, grid_h, grid_w]
        x = traces.view(batch_size, grid_h, grid_w, num_concepts).permute(0, 3, 1, 2).contiguous()

        # Depthwise 2D convolution: each concept channel diffuses independently across space
        weight = self.kernel.to(dtype=x.dtype).expand(num_concepts, 1, self.kernel_size, self.kernel_size)
        x_diffused = F.conv2d(x, weight, padding=self.kernel_size // 2, groups=num_concepts)

        # [B, C, H, W] -> [B, P, C]
        return x_diffused.permute(0, 2, 3, 1).reshape(batch_size, num_patches, num_concepts)

class CrossAttentionHeadParameterFree(nn.Module):
    """
    Given a frame of P patches, and let embedding size D, we can describe the current frame f_t as a tensor of shape [P,D].
    The idea is to instantiate parameter-free cross-attention head over patch-level eligibility traces.

    - Q: visual embeddings of current frame `t`    -> [B, P, D]
    - K: visual embeddings of previous frame `t-1` -> [B, P, D]
    - V: eligibility traces `self.traces`          -> [B, P, num_concepts]

    Modes:
    - 'full':  each patch attends over all P patches of frame `t-1` ([B, P, P]).
    - 'local': each patch attends only over a `window_size x window_size`
               neighborhood centered at its grid position ([B, P, K^2]).
    
    By doing this we're preserving the temporal manner by comparing f_t and f_t-1, but we're also somewhat
    preserving the whole history of the traces.

    L2 normalization is mandatory!
    """
    def __init__(
        self,
        mode: Literal["full", "local"] = "local",
        window_size: int = 3,
        temperature: float = 0.05,
    ):
        super().__init__()
        if mode not in ("full", "local"):
            raise ValueError(f"mode must be 'full' or 'local', got {mode}.")
        if mode == "local" and (window_size < 1 or window_size % 2 == 0):
            raise ValueError(f"window_size must be a positive odd integer, got {window_size}.")
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}.")
        
        self.mode = mode
        self.window_size = window_size
        self.temperature = temperature

    @staticmethod
    def _resolve_grid(num_patches: int, patch_grid_hw: tuple[int, int] | None) -> tuple[int, int]:
        if patch_grid_hw is None:
            side = math.isqrt(num_patches)
            if side * side != num_patches:
                raise ValueError(
                    f"Cannot infer square grid from num_patches={num_patches}; pass `patch_grid_hw=(H, W)` explicitly."
                )
            return side, side
        grid_h, grid_w = patch_grid_hw
        if grid_h * grid_w != num_patches:
            raise ValueError(f"`patch_grid_hw={patch_grid_hw}` does not match `num_patches={num_patches}`.")
        return grid_h, grid_w

    def forward(
        self,
        curr_frame: torch.Tensor,
        previous_frame: torch.Tensor,
        traces:torch.Tensor,
        patch_grid_hw: tuple[int, int] | None = None, 
    ) -> torch.Tensor:
        """
        curr_frame = [B,P,D] <-- Q
        previous_frame = [B,P,D] <-- K
        traces = [B,P,num_concepts] <-- V

        attention_matrix = softmax(1/t * Q_norm @ K_norm.T)
        """

        assert curr_frame.shape == previous_frame.shape, f"Something went wrong while comparing the shape of the current frame and the previous one. Current frame shape: {curr_frame.shape} | Previous frame shape: {previous_frame.shape}"
        assert curr_frame.shape[:2] == traces.shape[:2], f"Batch/patch mismatch between curr_frame {curr_frame.shape[:2]} and traces {traces.shape[:2]}"

        batch_size, num_patches, feature_size = curr_frame.shape
        num_concepts = traces.shape[-1]

        normalized_Q = nn.functional.normalize(curr_frame, p=2.0, dim=-1) # [B, P, D]
        normalized_K = nn.functional.normalize(previous_frame, p=2.0, dim=-1) # [B, P, D]

        if self.mode == "full":
            # k_transposed = normalized_K.T = [B,D,P]
            k_transposed = normalized_K.permute(0, 2, 1)
            matching_matrix = (1 / self.temperature) * (normalized_Q @ k_transposed)

            # [B,P,P]
            attention_matrix = nn.functional.softmax(matching_matrix, dim=-1)
            return attention_matrix @ traces # [B, P, num_concepts]

        if self.window_size == 1:
            return traces
        

        # From here it starts the local cross attention head
        
        # Why NOT use F.unfold on `traces`?
        #   If C = 14999 concepts, K = 7 (K^2 = 49), P = 1024, B = 4 (fp32):
        #     - unfolding `traces` -> [B, P, K^2, C] = 11.21 GiB (x2 with permute copy)
        #     - full attention     -> [B, P, P]      = 16.00 MiB (718x smaller)
        #       plus `traces` stays untouched at [B, P, C] = 234.36 MiB.
        
        grid_h, grid_w = self._resolve_grid(num_patches=num_patches, patch_grid_hw=patch_grid_hw)
        radius = self.window_size // 2

        # here the goal is to create a boolean mask to understand the patches inside the window. To do this we first build rows and cols:
        # rows and cols are two 1D tensor containing the coordinates to every flattened patch index.
        # Both rows and cols have shape [P] where P = grid_h *grid_w
        # Before seeing the example, remember that repeat_interleave repeats EACH item consecutively: e.g. [1,2,3].repeat_interleave(2) = [1,1,2,2,3,3]
        # Whereas .repeat() repeats the whole sequence, e.g: [1,2,3].repeat(2) = [1,2,3,1,2,3]. As u can see the shape is the same.
        # Suppose now to have an image of 9 patches, hence a 3x3 grid. The syntax will be patch_id (2d coordinates)
        # | 0 (0,0) | 1 (0,1) | 2 (0,2)
        # | 3 (1,0) | 4 (0,1) | 5 (0,2)
        # | 6 (2,0) | 7 (2,1) | 8 (2,2)
        # As you can see, the pattern is the same. Analyze the 2d coordinates:
        # - the column index is always 0,..,grid_w-1 no matter the row
        # - whereas the row index is always 0,0,0 or 1,1,1 no matter the row
        # And we're doing exactly this by building rows and cols
        rows = torch.arange(grid_h, device=curr_frame.device).repeat_interleave(grid_w)
        cols = torch.arange(grid_w, device=curr_frame.device).repeat(grid_h)

        # At this point, we have the 2d coordinates, both 1D tensors have shape [P] and we want a boolean mask of shape [P,P]
        # We analyze only the rows tensor (the cols tensor is the same).
        # - rows.unsqueeze(0) --> shape [1,P] <-- has become a row vector
        # - rows.unsqueeze(1) --> shape [P,1] <-- has become a column vector
        # When subtracting [P,1] - [1,P] broadcasting kicks in having a result of [P,P]. Thus the entry (i,j) is literally: rows[i] - rows[j]
        # Let's see an example: suppose rows = [0,0,1,1,2,2]
        # When broadcasting is enabled (hence both rows.unsqueeze(0) and rows.unsqueeze(1) becomes [P,P]) they'll become:
        # rows.unsqueeze(0)         rows.unsqueeze(1)
        # [0,0, 1,1, 2,2]           [0,0, 0,0, 0,0]
        # [0,0, 1,1, 2,2]           [0,0, 0,0, 0,0]
        # [0,0, 1,1, 2,2]           [1,1, 1,1, 1,1]
        # [0,0, 1,1, 2,2]           [1,1, 1,1, 1,1]
        # [0,0, 1,1, 2,2]           [2,2, 2,2, 2,2]
        # [0,0, 1,1, 2,2]           [2,2, 2,2, 2,2]
        
        # Doing the subtraction and applying the .abs() on it is equal to compute the distance, which cna be compared with the radius
        # to understand if the single patch falls inside the window
        local_mask = (
            (rows.unsqueeze(1) - rows.unsqueeze(0)).abs() <= radius
        ) & (
            (cols.unsqueeze(1) - cols.unsqueeze(0)).abs() <= radius
        )  # [P, P]

        # Now we compute the matching matrix Q@K.transposed
        matching = (normalized_Q @ normalized_K.transpose(-2, -1)) / self.temperature  # [B, P, P]

        # We fill with -inf all the patches that do not fall inside the window.
        # .unsqueeze(0) reshapes [P, P] -> [1, P, P] so the SAME spatial mask
        # broadcasts across all B clips in the batch.
        matching = matching.masked_fill(~local_mask.unsqueeze(0), -float("inf"))
        attention = F.softmax(matching, dim=-1)  # [B, P, P]

        return attention @ traces  # [B, P, C]

class Grace(InterpretableCLIP):
    """Interpretable CLIP-like model with a concepts bottleneck and contrastive-based disentanglement."""

    def __init__(
        self,
        features_size: int,
        text_concepts: list[str],
        concepts_embds: torch.Tensor,
        hidden_size: int = 768,
        # Loss weights for concepts-based reconstruction and disentanglement
        loss_weight_concepts: float = 1.0,
        loss_weight_rec: float = 1.0,
        loss_weight_ent_reg: float = 0.0,
        # Reconstruction projection
        proj_type: ProjType = "linear",
        scoring_act_func: ScoringActFunc = "sigmoid",
        # Regularization strategy
        reg_strategy: Literal["dirichlet", "entropy", "l1"] = "dirichlet",
        # Temperatures parameters for the different losses and distributions
        visual_rec_temperature: float = 0.05,
        reconstruction_temperature: float = 0.05,
        dirichlet_alpha: float = 0.0,
        symm_jsd: bool = False,
        gram_regularization: bool = False,
        center_before_activations: bool = False,
        threshold: float = 1e-2,
        soft_gating: bool = True,
        # Eligibility traces parameters
        with_traces: bool = False,
        is_traces_at_patch_level: bool = None,
        traces_after_softmax: bool = True,
        alpha_traces: float | None = None,
        gamma_traces: float | None = None,
        decay_traces: Literal["linear", "quadratic", "cosine_similarity"] = "linear",
        size_sliding_window_past_embeddings: int | None = None,
        fill_past_embeddings_every: int | None = None,
        with_kernel: bool = False,       
        kernel_size_traces: int = 1,
        kernel_type_traces: Literal["gaussian", "exponential"] = "gaussian",
        beta_traces: float = 0.0,
        with_cross_attention: bool = False,
        cross_attn_mode: Literal["full", "local"] = "local",
        cross_attn_window_size: int = 3,
        cross_attn_temperature: float = 0.05,
        **kwargs,
    ) -> None:
        """GRACE: a concepts bottleneck that decomposes visual embeddings into weighted text concepts.

        Parameters
        ----------
        features_size : int
            Size of the input (backbone) features.
        text_concepts : List[str]
            Human-readable names of the concepts, in the same order as `concepts_embds`.
        concepts_embds : torch.Tensor
            Pretrained concepts embeddings, shape (num_concepts, features_size).
        hidden_size : int, optional
            Hidden size of the visual highlighter MLP, by default 768
        loss_weight_concepts : float, optional
            Weight of the concepts-based disentanglement loss, by default 1.0
        loss_weight_rec : float, optional
            Weight of the (visual) reconstruction loss, by default 1.0
        loss_weight_ent_reg : float, optional
            Weight of the regularization loss (see `reg_strategy`), by default 0.0
        proj_type : ProjType, optional
            Type of projection applied to the concept embeddings before reconstruction,
            by default "linear"
        scoring_act_func : ScoringActFunc, optional
            Activation function for the highlighter scores, by default "sigmoid"
        reg_strategy : {"dirichlet", "entropy", "l1"}, optional
            Strategy used to regularize the reconstruction weights, by default "dirichlet"
        visual_rec_temperature : float, optional
            Temperature for the visual reconstruction (CLIP) loss, by default 0.05
        reconstruction_temperature : float, optional
            Temperature used when turning reconstruction weights into a distribution
            over concepts, by default 0.05
        dirichlet_alpha : float, optional
            Alpha parameter for the Dirichlet regularization, by default 0.0
        symm_jsd : bool, optional
            Whether to make the concepts disentanglement loss symmetric (i.e. also push
            unrelated samples' concepts apart), by default False
        gram_regularization : bool, optional
            Whether to add a Gram-matrix regularization term to the reconstruction loss,
            to better preserve intra-modal pairwise similarities, by default False
        center_before_activations : bool, optional
            Whether to center visual features on the dataset mean (`mean_visual_embds`)
            before computing concept activations, by default False
        threshold : float, optional
            Activation threshold below which concepts are (softly or hardly) gated out
            of the reconstruction, by default 1e-2
        soft_gating : bool, optional
            Whether to gate low-activation concepts with a smooth sigmoid-based penalty
            instead of hard-masking them to -inf, by default True
        with_traces: bool
            Whether you want to augment grace with eligibility traces to mantain the state
            over the temporal axis
        is_traces_at_patch_level: bool, optional
            It separates two distinct behaviours of the traces. If True there will be traces
            for each patch [B,P,num_concepts], if not there will be only one pair of traces [B, num_concepts]
        traces_after_softmax: bool
            It allows to control where to compute and aggregate the traces. If True it does the computation and the 
            aggregation on the already softmaxed concepts (we must re-normalize after adding the traces), otherwise
            the computation is directly done on logits
        alpha_traces: float, optional
            It is the hyperparameter to regulate how strong we want the traces to influence 
            the weights
        gamma_traces: float, optional
            It is the hyperparameter to regulate the decay of the traces
        decay_traces: Literal
            There are three possible behaviours for the decaying of the traces: linear (gamma
            is used as it is), quadratic (gamma^2) and cosine_simlarity. This last one is expected
            to work better if the patch_level flag is active, because the idea is to decay the traces
            based on the similarity of the two patches
        size_sliding_window_past_embeddings: int, optional
            If the decaying method is "cosine_simlarity", we want to compare the current patches
            with the past ones. This parameter regulates how far we look back for the embeddings
        fill_past_embeddings_every: int, optional
            This is extremely related to the previous parameter. If we're using the "cosine_similarity"
            technique, this parameter might impact its results because two consecutive frames are, with
            a high probability, very similar, leading to a high similarity and thus to a very small
            decay of the traces. This hyperparameter regulates how frequent we push the embeddings into
            the sliding window
        kernel_size_traces: int
            Sliding kernel which contains the weights (not learnable) whose traces must be multiplied with
        kernel_type_traces: Literal
            It indicates the type of the kernel, which highly influentiates how the kernel weights decay from
            the center. Using a gaussian kernel we have a softer kernel at the center but a harsher one at the border,
            whereas using an exponential kernel the behaviour is sharper 
        beta_traces: float
            It regulates the weights inside the kernel
        """

        super().__init__(features_size, text_concepts, concepts_embds)

        assert scoring_act_func in ["softplus", "tanh", "sigmoid", "identity"], f"Invalid scoring activation function: {scoring_act_func}"
        assert reg_strategy in ["dirichlet", "entropy", "l1"], f"Invalid regularization strategy: {reg_strategy}"
        assert proj_type in ["linear", "linear_nobias", "ortholinear", "mlp", "identity"], f"Invalid projection type: {proj_type}"

        # --- Store the configuration ---
        self.hidden_size = hidden_size
        self.proj_type = proj_type
        self.scoring_act_func = scoring_act_func
        self.reg_strategy = reg_strategy

        # Loss weights
        self.loss_weight_concepts = loss_weight_concepts
        self.loss_weight_rec = loss_weight_rec
        self.loss_weight_ent_reg = loss_weight_ent_reg

        # Loss parameters
        self.visual_rec_temperature = visual_rec_temperature
        self.reconstruction_temperature = reconstruction_temperature
        self.dirichlet_alpha = dirichlet_alpha

        # Flags
        self.symm_jsd = symm_jsd
        self.gram_regularization = gram_regularization
        self.center_before_activations = center_before_activations
        self.soft_gating = soft_gating
        self.threshold = threshold

        # Eligibility Traces
        assert decay_traces in ["linear", "quadratic", "cosine_similarity"], f"Invalid decay_traces strategy: {decay_traces}"
        self.with_traces = with_traces
        self.is_traces_at_patch_level = is_traces_at_patch_level
        self.traces_after_softmax = traces_after_softmax
        self.alpha_traces = alpha_traces
        self.gamma_traces = gamma_traces
        self.decay_traces = decay_traces
        self.size_sliding_window_past_embeddings = size_sliding_window_past_embeddings
        self.fill_past_embeddings_every = fill_past_embeddings_every
        
        if self.with_traces:
            if self.alpha_traces is None:
                raise ValueError("If `with_traces=True`, `alpha_traces` must be provided.")
            if self.decay_traces in ["linear", "quadratic"] and self.gamma_traces is None:
                raise ValueError(f"If `decay_traces='{self.decay_traces}'`, `gamma_traces` must be provided.")
            if self.decay_traces == "cosine_similarity":
                if self.size_sliding_window_past_embeddings is None or self.size_sliding_window_past_embeddings <= 0:
                    raise ValueError("If you use the cosine similarity as decaying method, you must pass a proper window size (> 0)")
                if self.fill_past_embeddings_every is None or self.fill_past_embeddings_every <= 0:
                    raise ValueError("If you use the cosine similarity as decaying method, you must pass a proper value for filling the embedding every t frame (> 0)")
            
        # --- Log the full configuration, for reproducibility ---
        logger.info("Initializing Grace model: features_size=%d, num_concepts=%d, hidden_size=%d", self.features_size, len(self.concepts.weight), self.hidden_size)
        logger.info("Loss weights: concepts=%.4f, rec=%.4f, ent_reg=%.4f", self.loss_weight_concepts, self.loss_weight_rec, self.loss_weight_ent_reg)
        logger.info("Loss temperatures: visual_rec=%.4f, reconstruction=%.4f", self.visual_rec_temperature, self.reconstruction_temperature)
        logger.info("Reconstruction: proj_type=%s, scoring_act_func=%s, reg_strategy=%s, dirichlet_alpha=%.4f", self.proj_type, self.scoring_act_func, self.reg_strategy, self.dirichlet_alpha)
        logger.info("Gating: soft_gating=%s, threshold=%.4f", self.soft_gating, self.threshold)
        logger.info("Flags: symm_jsd=%s, gram_regularization=%s, center_before_activations=%s", self.symm_jsd, self.gram_regularization, self.center_before_activations)
        if self.with_traces:
            logger.info(
                "Eligibility traces: with_traces=%s, is_traces_at_patch_level=%s, traces_after_softmax=%s, alpha_traces=%s, gamma_traces=%s, decay_traces=%s, size_sliding_window_past_embeddings=%s, fill_past_embeddings_every=%s, with_kernel=%s, kernel_size_traces=%d, kernel_type_traces=%s, beta_traces=%f, with_cross_attention=%s, cross_attention_mode=%s, cross_attention_window_size=%d, temperature_cross_attention=%f",
                self.with_traces,
                self.is_traces_at_patch_level,
                self.traces_after_softmax,
                self.alpha_traces,
                self.gamma_traces,
                self.decay_traces,
                self.size_sliding_window_past_embeddings,
                self.fill_past_embeddings_every,
                with_kernel,
                kernel_size_traces,
                kernel_type_traces,
                beta_traces,
                with_cross_attention,
                cross_attn_mode,
                cross_attn_window_size,
                cross_attn_temperature,
            )
        if kwargs:
            logger.info("Additional (unrecognized) keyword arguments: %s", kwargs)

        # --- Build the model's submodules ---
        self.visual_highlighter_proj = self._build_highlighter(self.scoring_act_func)
        # Learnable mapping applied to the (frozen) concept embeddings before they are
        # used to reconstruct the visual features.
        self.concepts_proj = self._build_reconstruction_projection(self.proj_type, self.features_size)

        self.spatial_kernel = None
        self.cross_attention_head = None
        if self.with_traces:
            self.reset_temporal_state()
            if self.is_traces_at_patch_level:
                if with_kernel:
                    self.spatial_kernel = SpatialTraceKernel(
                        kernel_size=kernel_size_traces,
                        k_type=kernel_type_traces,
                        beta=beta_traces,
                        normalize=True,
                    )

                if with_cross_attention:
                    self.cross_attention_head = CrossAttentionHeadParameterFree(
                        mode=cross_attn_mode,
                        window_size=cross_attn_window_size,
                        temperature=cross_attn_temperature,
                    )
            elif kernel_size_traces > 1 and with_kernel:
                raise ValueError("`kernel_size_traces > 1` is only supported when `is_traces_at_patch_level=True`.")
            elif with_cross_attention:
                raise ValueError("The cross attention head can be enabled only if the traces are at patch level")

    def reset_temporal_state(self) -> None:
        """Reset temporal state"""
        self.counter_frames = 0
        self.past_embeddings = None
        self.traces = None

    def _aggregate_granularity(self, x: torch.Tensor) -> torch.Tensor:
        """Select the spatial granularity for eligibility traces.

        Given an input tensor `x` of shape `[B, P, D]` (where `B` is the video batch size,
        `P = num_patches` is the number of spatial tokens per frame, and `D` is either
        `num_concepts` or `features_size`):
        - If `is_traces_at_patch_level=True`: keeps all `P` patches intact, returning `[B, P, D]`.
        - If `is_traces_at_patch_level=False`: averages across the patch dimension (`dim=1`),
          collapsing the spatial grid into a single global scene descriptor of shape `[B, 1, D]`.
        """
        return x if self.is_traces_at_patch_level else x.mean(dim=1, keepdim=True)

    def _get_traces(self, weights: torch.Tensor, current_embedding: torch.Tensor | None = None, avg_past_embeddings: torch.Tensor | None = None) -> torch.Tensor:
        """Compute updated eligibility traces: `e_t = w_t + decay_factor * e_{t-1}`.

        Parameters
        ----------
        weights : torch.Tensor
            Concept weights at the current frame, shape `[B, P, num_concepts]`, where `B` is the
            batch size and `P (= num_patches)` if patch-level else `P = 1` (global-level).
        current_embedding : torch.Tensor | None
            Visual embedding at the current frame, shape `[B, P, features_size]`. Required when
            `decay_traces == "cosine_similarity"`.
        avg_past_embeddings : torch.Tensor | None
            Temporal mean of the sliding window of past visual embeddings, shape `[B, P, features_size]`.
            Required when `decay_traces == "cosine_similarity"`.

        Returns
        -------
        torch.Tensor
            Updated eligibility traces of shape `[B, P, num_concepts]`.
        """
        if self.decay_traces == "linear":
            decay_factor = self.gamma_traces
        elif self.decay_traces == "quadratic":
            decay_factor = self.gamma_traces ** 2
        else:
            if current_embedding is None or avg_past_embeddings is None:
                raise ValueError("The decay of the traces is based on cosine similarity, both embeddings passed as parameter must be not None!")
            # Cosine similarity is computed along `features_size` (`dim=-1`), producing shape `[B, P]`.
            # We clamp it to [0, 1] to prevent negative decay factors on abrupt scene changes, scale by
            # `gamma_traces`, and unsqueeze to `[B, P, 1]` so it broadcasts across `num_concepts`.
            decay_factor = self.gamma_traces * torch.clamp(nn.CosineSimilarity(dim=-1, eps=1e-6)(current_embedding, avg_past_embeddings), min=0.0).unsqueeze(-1)

        return weights + decay_factor * self.traces
    
    def _push_to_tensor(self, tensor_to_be_pushed: torch.Tensor, embedding_to_be_pushed: torch.Tensor) -> torch.Tensor:
        """Append a new frame embedding to the sliding window buffer along the temporal window axis (`dim=2`).

        Both `tensor_to_be_pushed` (`[B, P, W, features_size]`) and `embedding_to_be_pushed`
        (`[B, P, 1, features_size]`) use:
        - `B`: batch size (number of clips)
        - `P`: `num_patches` if patch-level else `1` (global-level)
        - `W`: current number of frames stored in the sliding window (`<= size_sliding_window_past_embeddings`)
        """
        if tensor_to_be_pushed.shape[2] >= self.size_sliding_window_past_embeddings:
            # With this line we are basically removing the oldest embedding
            tensor_to_be_pushed = tensor_to_be_pushed[:, :, 1:, :]

        return torch.cat((tensor_to_be_pushed, embedding_to_be_pushed), dim=2)

    
    def _build_highlighter(self, act_func: ScoringActFunc) -> nn.Module:
        """Build the highlighter module.

        The highlighter is an MLP, followed by `act_func`, that maps visual features to
        one saliency score per concept. Concept activations are multiplied by these
        scores before reconstruction, letting the model attenuate or amplify concepts
        that are only weakly relevant to a given sample.

        Parameters
        ----------
        act_func : ScoringActFunc
            Activation function applied to the output scores.

        Returns
        -------
        nn.Module
            The highlighter module.
        """
        acts = {"sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "softplus": nn.Softplus, "identity": nn.Identity}

        return nn.Sequential(
            nn.Linear(self.features_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, len(self.concepts.weight)),
            acts[act_func](),
        )

    @staticmethod
    def _build_reconstruction_projection(proj_type: ProjType, backbone_size: int, hidden_size: int = 1024) -> nn.Module:
        """Build the projection applied to concept embeddings before reconstruction.

        This lets the (frozen) concept embeddings be remapped into a space better
        suited for reconstructing the backbone's visual features.

        Parameters
        ----------
        proj_type : ProjType
            Projection type: "linear", "linear_nobias", "ortholinear", "mlp" or "identity".
        backbone_size : int
            Size of the backbone's features (input and output size of the projection).
        hidden_size : int, optional
            Hidden size of the "mlp" projection, by default 1024

        Returns
        -------
        nn.Module
            The reconstruction projection.
        """
        if proj_type == "linear" or proj_type == "linear_nobias":
            return nn.Linear(backbone_size, backbone_size, bias=(proj_type == "linear"))

        if proj_type == "ortholinear":
            # Orthogonally-parametrized linear layer (no bias), so the projection
            # preserves norms and pairwise distances between concept embeddings.
            return torch.nn.utils.parametrizations.orthogonal(nn.Linear(backbone_size, backbone_size, bias=False))

        if proj_type == "mlp":
            return nn.Sequential(
                nn.Linear(backbone_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, backbone_size),
            )

        # "identity": no projection.
        return nn.Identity()

    def _reconstruct(self, rec_weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Turn raw (highlighted) concept activations into a sparse reconstruction.

        The raw activations are gated at `self.threshold` (softly or hardly, see `soft_gating`) and
        turned into a probability distribution over concepts with a softmax, which is
        then used to reconstruct the input features as a weighted sum of concept
        embeddings.

        Parameters
        ----------
        rec_weights : torch.Tensor
            Raw (highlighted) concept activations, shape (B, num_concepts).

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            The reconstruction weights (a distribution over concepts, sums to 1 along
            the last dimension) and the reconstructed features.
        """
        concepts = self.concepts_proj(self.concepts.weight.detach())  # type: ignore

        if self.soft_gating:
            # Soft gating: a steep sigmoid around `threshold` smoothly pushes
            # sub-threshold activations towards -inf, encouraging sparsity while
            # remaining differentiable everywhere.
            rec_weights = rec_weights + torch.log(torch.sigmoid(100 * (rec_weights - self.threshold)) + 1e-12)
        else:
            # Hard gating: activations below the threshold are dropped entirely.
            rec_weights = rec_weights.masked_fill(rec_weights < self.threshold, -float("inf"))

        # Temperature-scaled softmax turns the gated activations into a distribution
        # over concepts.
        rec_weights = (rec_weights / self.reconstruction_temperature).softmax(-1)

        # Reconstruct the original features as a weighted sum of (normalized) concepts
        return rec_weights, rec_weights @ F.normalize(concepts, dim=-1)

    def _compute_raw_logits(self, visual_features: torch.Tensor) -> torch.Tensor:
        """Compute raw (highlighted) pre-gating, pre-softmax concept logits of shape `[..., num_concepts]`."""
        if self.center_before_activations:
            centered_visual_features = F.normalize(visual_features, p=2, dim=-1) - F.normalize(self.mean_visual_embds, p=2, dim=-1)
            activations = F.normalize(centered_visual_features, dim=-1) @ F.normalize(self.concepts.weight.detach(), dim=-1).T
        else:
            activations = F.normalize(visual_features, dim=-1) @ F.normalize(self.concepts.weight.detach(), dim=-1).T

        # Highlight (rescale) concept activations with a per-sample saliency score
        scores = self.visual_highlighter_proj(visual_features)
        return activations * scores

    def _reconstruct_from_features(self, visual_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute instantaneous concept weights and reconstructed features from visual embeddings.

        Works seamlessly on any leading dimensions (e.g. `[L, features_size]` for images or
        `[B, P, features_size]` for a video frame slice).
        """
        highlighted_activations = self._compute_raw_logits(visual_features=visual_features)
        return self._reconstruct(highlighted_activations)

    def encode_image(self, visual_features: torch.Tensor, return_weights: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode visual features through the concepts bottleneck.

        Visual features are matched against the concept bank via cosine similarity,
        the resulting activations are rescaled by a per-sample, per-concept saliency
        score from the highlighter, and the highlighted activations are sparsified and
        used to reconstruct the visual features as a weighted sum of concept embeddings.

        Parameters
        ----------
        visual_features : torch.Tensor
            Input visual features, shape (B, features_size).
        return_weights : bool, optional
            Whether to also return the reconstruction weights, by default False

        Returns
        -------
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]
            The reconstructed visual features, shape (B, features_size), or, if `return_weights`
            is True, a tuple of (reconstructed visual features, reconstruction weights of shape
            (B, num_concepts)).
        """
        rec_weights, rec_visual_features = self._reconstruct_from_features(visual_features=visual_features)

        if return_weights:
            return rec_visual_features, rec_weights

        return rec_visual_features

    def encode_video(
        self,
        visual_features: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        return_weights: bool = False,
        return_features: bool = True,
        on_step=None,
        patch_grid_hw: tuple[int, int] | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
        """
        Encode a batch of video visual features frame-by-frame with optional eligibility traces.

        Parameters
        ----------
        visual_features : torch.Tensor
            Patch-level visual embeddings for a batch of video clips, with shape
            `[B, T, P, D]` (`batch_size`, `num_frames`, `num_patches`, `features_size`).
        valid_mask : torch.Tensor, optional
            Boolean mask of shape `[B, T]` indicating which frames are real (`True`) and which
            ones are right-padded (`False`) due to variable clip lengths inside the batch.
            If `None`, all frames are treated as valid.
        return_weights : bool, optional
            If `True`, allocates and returns the full `[B, T, P, num_concepts]` concept weight
            tensor. Keep `False` during large-scale evaluation to avoid heavy VRAM/PCIe overhead.
        return_features : bool, optional
            If `True`, allocates and returns the full `[B, T, P, D]` reconstructed patch
            embeddings tensor.
        on_step : callable, optional
            Optional callback `on_step(t, rec_features, rec_weights)` invoked at every timestep `t`
            directly on GPU (e.g., to compute per-frame APs on the fly without storing full videos).
        patch_grid_hw: tuple
            Patch grid height and width `(H, W)` with `H * W == P`. Required for non-square grids
            when using `SpatialTraceKernel` or local `CrossAttentionHeadParameterFree`.
        
        Returns
        -------
        torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None
            Depending on `return_features` and `return_weights`, returns `rec_visual_features`,
            `rec_weights_out`, a tuple of both, or `None` when evaluation is handled via `on_step`.
        """
        # Always reset temporal states (`self.traces`, `self.past_embeddings`, `self.counter_frames`)
        # before processing a new batch of independent video clips so history never leaks across batches.
        self.reset_temporal_state()

        batch_size, num_frames, num_patches, features_size = visual_features.shape

        # If no mask is provided, assume every clip in the batch has full length `num_frames`
        if valid_mask is None:
            valid_mask = torch.full((batch_size, num_frames), fill_value=True, dtype=torch.bool, device=visual_features.device)

        # Pre-allocate output buffers ONLY when explicitly requested.
        # During evaluation with `on_step`, both flags are False so we save tens of GBs of VRAM.
        rec_visual_features = (
            torch.empty((batch_size, num_frames, num_patches, features_size), dtype=visual_features.dtype, device=visual_features.device)
            if return_features
            else None
        )
        rec_weights_out = (
            torch.empty((batch_size, num_frames, num_patches, len(self.concepts.weight)), dtype=visual_features.dtype, device=visual_features.device)
            if return_weights
            else None
        )

        prev_feat_t = None
        for t in range(num_frames):
            # Cast the current frame embeddings to float32 (`[B, P, D]`) so GRACE's linear
            # projections and trace updates run at full precision even if extracted in bfloat16.
            feat_t = visual_features[:, t].float()  # [B, P, features_size]

            if not self.with_traces:
                # Static frame-level decomposition:
                #   - rec_weights  : [B, P, num_concepts] (non-negative concept activations per patch)
                #   - rec_features : [B, P, features_size] (reconstructed patch embeddings)
                rec_weights, rec_features = self._reconstruct_from_features(feat_t)

            else:
                raw_logits = self._compute_raw_logits(feat_t)
                # On the first frame (t = 0), initialize the eligibility trace buffer with zeros.
                # Note on spatial granularity `N` returned by `_aggregate_granularity`:
                #   - If `is_traces_at_patch_level=True`  -> N = P (one trace vector per patch: [B, P, num_concepts])
                #   - If `is_traces_at_patch_level=False` -> N = 1 (one global trace per frame: [B, 1, num_concepts])

                # initialize temporal state on the first frame ( t = 0 )
                if self.traces is None:
                    self.traces = torch.zeros_like(self._aggregate_granularity(raw_logits))  # [B, N, num_concepts]
                    if self.decay_traces == "cosine_similarity":
                        # Sliding window buffer of past visual embeddings: [B, N, W, features_size] (initially W = 1)
                        self.past_embeddings = self._aggregate_granularity(feat_t).unsqueeze(2)

                # saving the unperturbed state before diffusion/warping so padded clips can restore it
                old_traces = self.traces
                step_traces = old_traces

                # for t > 0, propagate/warp traces from t-1 to t
                if self.is_traces_at_patch_level and self.counter_frames > 0:
                    if self.spatial_kernel is not None: 
                        step_traces = self.spatial_kernel(step_traces, patch_grid_hw=patch_grid_hw)
                    if self.cross_attention_head is not None and prev_feat_t is not None:
                        step_traces = self.cross_attention_head(
                            feat_t,
                            prev_feat_t,
                            step_traces,
                            patch_grid_hw=patch_grid_hw,
                        )

                # we overwrite the results so that we can get the updated traces using _get_traces
                self.traces = step_traces
                self.counter_frames += 1

                #we inject traces into the current frame prediction
                if self.traces_after_softmax:
                    # Inject temporal memory into current concept activations and re-normalize so weights
                    # remain a valid probability distribution along the concept dimension (`sum = 1`).
                    # If N = 1 (frame-level traces), `[B, 1, num_concepts]` broadcasts across all `P` patches.
                    rec_weights, rec_features = self._reconstruct(raw_logits)
                    rec_weights = rec_weights + self.alpha_traces * self.traces
                    rec_weights = rec_weights / rec_weights.sum(dim=-1, keepdim=True)
                    trace_source = rec_weights
                else:
                    # Add traces to pre-gating logits, then apply gating + temperature-scaled softmax
                    updated_logits = raw_logits + self.alpha_traces * self.traces
                    rec_weights, rec_features = self._reconstruct(updated_logits)
                    
                    # Clamp at 0 when updating the trace buffer so negative cosine similarities do not drift
                    # trace_source = torch.clamp(updated_logits, min=0.0)
                    trace_source = torch.clamp(updated_logits - self.threshold, min=0.0)

                # we update the sliding window buffer if decay uses cosine similarity
                if self.decay_traces == "cosine_similarity":
                    current_embedding = self._aggregate_granularity(feat_t)  # [B, N, features_size]

                    if self.counter_frames > 1 and self.counter_frames % self.fill_past_embeddings_every == 0:
                        # Reshape `valid_mask[:, t]` (`[B]`) to `[B, 1, 1, 1]` so it broadcasts across
                        # spatial granularity `N`, window length `W`, and `features_size`.
                        mask_past_t = valid_mask[:, t].view(batch_size, 1, 1, 1)

                        if self.past_embeddings.shape[2] < self.size_sliding_window_past_embeddings:
                            # While the sliding window is still growing (`W -> W + 1`), `updated_past_embeddings`
                            # and `self.past_embeddings` have different sizes along `dim=2` (`W + 1` vs `W`),
                            # so `torch.where` cannot broadcast them directly.
                            # Instead, for clips that have already ended (`valid_mask[:, t] == False`), repeat
                            # their last valid stored embedding (`[:, :, -1:, :]`) rather than pushing
                            # zero-padded frames, keeping the window size uniform across the batch.
                            emb_to_push = torch.where(
                                mask_past_t,
                                current_embedding.unsqueeze(2),
                                self.past_embeddings[:, :, -1:, :],
                            )
                            self.past_embeddings = self._push_to_tensor(
                                tensor_to_be_pushed=self.past_embeddings,
                                embedding_to_be_pushed=emb_to_push,
                            )
                        else:
                            # Once the sliding window reaches `size_sliding_window_past_embeddings`,
                            # both tensors share the exact shape `[B, N, W_max, features_size]`.
                            # Apply the sliding window update only to active clips and freeze ended ones.
                            updated_past_embeddings = self._push_to_tensor(
                                tensor_to_be_pushed=self.past_embeddings,
                                embedding_to_be_pushed=current_embedding.unsqueeze(2),
                            )
                            self.past_embeddings = torch.where(mask_past_t, updated_past_embeddings, self.past_embeddings)

                    # Mean embedding across the sliding window dimension (`dim=2`) -> [B, N, features_size]
                    avg_past_embeddings = self.past_embeddings.mean(dim=2)
                else:
                    current_embedding = None
                    avg_past_embeddings = None

                # Decay previous traces and accumulate the newly updated concept activations:
                #   new_traces = decay_factor * self.traces + gamma_traces * aggregated(rec_weights)
                new_traces = self._get_traces(
                    weights=self._aggregate_granularity(trace_source),
                    current_embedding=current_embedding,
                    avg_past_embeddings=avg_past_embeddings,
                )

                # Apply the update ONLY to clips where frame `t` is real (`valid_mask[:, t] == True`).
                # Padded clips keep their last valid trace state untouched.
                # Very similarly to what we do with the past_embeddings tensor
                mask_t = valid_mask[:, t].view(batch_size, 1, 1)
                self.traces = torch.where(mask_t, new_traces, old_traces)

                if self.cross_attention_head is not None:
                    prev_feat_t = feat_t if prev_feat_t is None else torch.where(mask_t, feat_t, prev_feat_t)

            if on_step is not None:
                on_step(t, rec_features, rec_weights)
            if return_features:
                rec_visual_features[:, t] = rec_features
            if return_weights:
                rec_weights_out[:, t] = rec_weights

        if return_features and return_weights:
            return rec_visual_features, rec_weights_out
        if return_features:
            return rec_visual_features
        if return_weights:
            return rec_weights_out
        return None
        

    def forward(self, visual_features: torch.Tensor, tags: torch.Tensor | None = None, **kwargs) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass through the interpretable model.

        Reconstructs the visual features, then computes the total training loss as a
        weighted sum of a visual reconstruction loss, a concepts-based disentanglement
        loss, and a regularization loss.

        Parameters
        ----------
        visual_features : torch.Tensor
            Visual features
        tags : Optional[torch.Tensor], optional
            Optional sample-level tags used to determine positive/negative pairs for
            the disentanglement loss, by default None (every sample is treated as
            having a unique, unmatched tag)
        **kwargs
            Additional keyword arguments (e.g. dataset metadata), ignored.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]
            Reconstructed visual features, total loss, and a dict of the individual
            (unweighted) loss components.
        """
        if tags is None:
            tags = torch.zeros((visual_features.shape[0], 1), device=self.device)

        rec_visual_features, rec_weights = self.encode_image(visual_features, return_weights=True)

        # Visual reconstruction loss: ensures intra-modal similarities are respected
        visual_rec_loss = self.clip_loss(rec_visual_features, visual_features.detach(), self.visual_rec_temperature)
        if self.gram_regularization:
            # Gram matrix regularization to better preserve intra-modal similarities
            gram_rec = F.normalize(rec_visual_features, dim=-1) @ F.normalize(rec_visual_features, dim=-1).T
            gram_orig = F.normalize(visual_features.detach(), dim=-1) @ F.normalize(visual_features.detach(), dim=-1).T
            visual_rec_loss += F.mse_loss(gram_rec, gram_orig)

        # Concepts-based disentanglement loss: pulls the reconstruction weights of
        # positively-tagged samples together (and, if symmetric, pushes negatives apart)
        concepts_loss = self.concepts_loss(rec_weights, tags, symmetric=self.symm_jsd)

        # Regularization loss on the reconstruction weights (normalized so it is
        # bounded between 0 and 1 for the "entropy" strategy)
        if self.reg_strategy == "dirichlet":
            reg_loss = -((self.dirichlet_alpha - 1) * torch.log(rec_weights + 1e-8)).mean(dim=-1).mean()
        elif self.reg_strategy == "entropy":
            reg_loss = -((rec_weights * (rec_weights + 1e-8).log()).sum(dim=-1) / torch.log(torch.tensor(rec_weights.shape[-1], device=self.device))).mean()
        elif self.reg_strategy == "l1":
            reg_loss = rec_weights.abs().mean()

        # Total loss: weighted sum of the individual components
        loss = self.loss_weight_concepts * concepts_loss + self.loss_weight_rec * visual_rec_loss + self.loss_weight_ent_reg * reg_loss

        return (
            rec_visual_features,
            loss,
            {
                "loss": loss,
                "concepts_loss": concepts_loss,
                "visual_rec_loss": visual_rec_loss,
                "reg_loss": reg_loss,
            },
        )

    def concepts_loss(self, weights: torch.Tensor, tags: torch.Tensor, symmetric: bool = False, epsilon: float = 1e-8) -> torch.Tensor:
        """Compute the concepts disentanglement loss.

        Pulls the reconstruction weight distributions of samples that share at least
        one tag closer together (in Jensen-Shannon divergence), so that samples
        depicting the same underlying concepts get similar reconstructions. If
        `symmetric`, it additionally pushes apart the distributions of samples that
        share no tag.

        Parameters
        ----------
        weights : torch.Tensor
            Reconstruction weights (distributions over concepts), shape (B, num_concepts).
        tags : torch.Tensor
            Sample-level tags, shape (B, num_tags). Two samples are considered a
            "positive" pair if their tag vectors have a positive dot product.
        symmetric : bool, optional
            Whether to compute a symmetric loss, by default False
        epsilon : float, optional
            Small value to avoid division by zero, by default 1e-8

        Returns
        -------
        torch.Tensor
            Concepts disentanglement loss.
        """
        weights_log = (weights + 1e-8).log()

        tags = tags.to(device=self.device).float()

        # Positive pairs: samples sharing at least one tag (upper triangle, no self-pairs)
        positive_targets = (tags @ tags.T > 0).float().fill_diagonal_(0)
        positive_targets = torch.triu(positive_targets, diagonal=1)

        # Negative pairs: samples sharing no tag (upper triangle, no self-pairs)
        negative_targets = (tags @ tags.T == 0).float().fill_diagonal_(0)
        negative_targets = torch.triu(negative_targets, diagonal=1)

        # Pairwise Jensen-Shannon divergence between all samples' reconstruction weights
        if weights.shape[0] ** 2 * weights.shape[1] > _MAX_PAIRWISE_ELEMENTS:
            # Too large to materialize (e.g. ImageNet: 512^2 x 15k concepts, ~16 GB per intermediate):
            # same values, computed a few rows at a time by a compiled kernel and recomputed in backward.
            jsd = _chunked_pairwise_jsd(weights)
        else:
            mixture = (0.5 * (weights[None, :] + weights[:, None]) + 1e-8).log()
            jsd = 0.5 * (
                # Entropy term                               Cross entropy term
                ((weights[None, :] * weights_log[None, :]) - weights[None, :] * mixture).sum(-1) + ((weights[:, None] * weights_log[:, None]) - weights[:, None] * mixture).sum(-1)
            )

        if symmetric:
            return (jsd * positive_targets).sum() / (positive_targets.sum() + epsilon) - (jsd * negative_targets).sum() / (negative_targets.sum() + epsilon)

        return (jsd * positive_targets).sum() / (positive_targets.sum() + epsilon)

    @property
    def device(self) -> torch.device:
        """Get the device where the model is located.

        Returns
        -------
        torch.device
            device where the model is located
        """
        return next(self.parameters()).device
