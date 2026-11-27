"""
OneFormer + Google SigLIP 2 Hybrid Land Use & Land Cover Detector for 360° Panoramas.

Combines:
  1. OneFormer DiNAT-L (Mapillary Vistas 65-class, read-only from D:\\MUMMAS\\OneFormer-main)
     for pixel-accurate Impervious surface fraction, Bare soil fraction, Open space,
     Cropland pixels, and Waterbody detection.
  2. SOTA Zero-Shot Vision-Language Model (`google/siglip2-base-patch16-224` with automatic
     fallback to `openai/clip-vit-base-patch32` and offline `oneformer_semantic_fallback`)
     evaluated across 4 horizontal azimuthal quadrant crops (`90°` perspective-like views)
     to classify Dominant Land Use (`Residential / Commercial / Industrial / Agricultural`)
     and gate rural agricultural cropland.

Computes all 6 Land Use & Land Cover parameters from `Camera_parameters_rank.pdf`:
  1. Impervious surface fraction     [%]        (Rank 1)
  2. Dominant land use               [Category] (Rank 2)
  3. Bare soil fraction              [%]        (Rank 3)
  4. Agricultural land cover (Rural) [%]        (Rank 4)
  5. Open space                      [%]        (Rank 5)
  6. Waterbody                       [Binary]   (Rank 6)
"""

import json
import logging
import os
import sys
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from .land_use_config import (
    CANONICAL_LAND_USE_CATEGORIES,
    CROPLAND_PROMPTS,
    LAND_USE_PROMPTS,
    LandUseClassifierMode,
    LandUseCoverConfig,
    resolve_oneformer_paths,
)
from .land_use_geometry import (
    LULC_ID_AGRICULTURAL,
    LULC_ID_BARE_SOIL,
    LULC_ID_IMPERVIOUS,
    LULC_ID_OPEN_SPACE,
    LULC_ID_WATERBODY,
    compute_frame_land_use_metrics,
    extract_azimuthal_quadrant_crops,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _ensure_msda_fallback_shim() -> None:
    """
    Ensure that importing OneFormer never fails with `ModuleNotFoundError: No module named
    'MultiScaleDeformableAttention'` on systems where CUDA is available in PyTorch
    but the custom C++ deformable attention extension has not been compiled.
    """
    if "MultiScaleDeformableAttention" in sys.modules:
        return
    try:
        import MultiScaleDeformableAttention  # noqa: F401
    except ImportError:
        import types

        shim = types.ModuleType("MultiScaleDeformableAttention")

        def _fallback_forward(
            value,
            value_spatial_shapes,
            value_level_start_index,
            sampling_locations,
            attention_weights,
            im2col_step,
        ):
            from oneformer.modeling.pixel_decoder.ops.functions.ms_deform_attn_func import (
                ms_deform_attn_core_pytorch,
            )

            return ms_deform_attn_core_pytorch(
                value, value_spatial_shapes, sampling_locations, attention_weights
            )

        def _fallback_backward(*args, **kwargs):
            raise NotImplementedError(
                "MultiScaleDeformableAttention backward is not required for inference."
            )

        shim.ms_deform_attn_forward = _fallback_forward
        shim.ms_deform_attn_backward = _fallback_backward
        sys.modules["MultiScaleDeformableAttention"] = shim


class OneFormerLandUseDetector:
    """
    OneFormer + SigLIP 2 Hybrid Land Use & Land Cover Detector for 360° Panoramas.
    """

    def __init__(
        self,
        config: Optional[LandUseCoverConfig] = None,
        repo_path: Optional[str] = None,
        config_file: Optional[str] = None,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        lazy_load: bool = False,
        custom_predictor: Optional[Callable[[np.ndarray], Dict[str, Any]]] = None,
        custom_vlm_classifier: Optional[
            Callable[[np.ndarray], Tuple[Optional[Dict[str, float]], Optional[List[Tuple[int, int, float]]]]]
        ] = None,
    ):
        self.config = config if config is not None else LandUseCoverConfig()

        resolved_repo, resolved_cfg, resolved_weights = resolve_oneformer_paths(
            repo_path=repo_path or self.config.oneformer_repo_path,
            config_path=config_file or self.config.config_file,
            weights_path=weights_path or self.config.weights_path,
        )
        self.repo_path = resolved_repo
        self.config_file = resolved_cfg
        self.weights_path = resolved_weights

        self.config.oneformer_repo_path = self.repo_path
        self.config.config_file = self.config_file
        self.config.weights_path = self.weights_path

        self.device = device
        self.predictor = custom_predictor
        self.custom_vlm_classifier = custom_vlm_classifier
        self.metadata = None
        self._is_loaded = custom_predictor is not None

        # SOTA VLM state (SigLIP 2 / CLIP / offline semantic fallback)
        self._vlm_model = None
        self._vlm_processor = None
        self._vlm_is_siglip = True
        self._vlm_device = "cpu"
        self._vlm_loaded = custom_vlm_classifier is not None
        self._vlm_prompt_texts: List[str] = []
        self._vlm_prompt_slices: Dict[str, Tuple[int, int]] = {}
        self._vlm_agri_slice: Tuple[int, int] = (0, 0)
        self.classifier_backend: str = (
            "custom_vlm"
            if custom_vlm_classifier is not None
            else (
                "oneformer_semantic_fallback"
                if self.config.classifier_mode == LandUseClassifierMode.ONEFORMER_SEMANTIC.value
                else "uninitialized"
            )
        )

        if not lazy_load and not self._is_loaded:
            self.load_model()

    def load_model(self) -> None:
        """Load OneFormer (with CUDA->CPU fallback) and the SOTA VLM land-use classifier."""
        if not self._is_loaded or self.predictor is None:
            self._load_oneformer()
        if not self._vlm_loaded and self.custom_vlm_classifier is None:
            self._load_vlm_classifier()

    def _load_oneformer(self) -> None:
        """Load the Detectron2 + OneFormer configuration and model weights once into memory."""
        if self._is_loaded and self.predictor is not None:
            return

        if not os.path.exists(self.repo_path):
            raise FileNotFoundError(
                f"OneFormer repository directory not found at: {self.repo_path}"
            )
        if not os.path.exists(self.config_file):
            raise FileNotFoundError(
                f"OneFormer YAML config file not found at: {self.config_file}"
            )
        if not os.path.exists(self.weights_path):
            raise FileNotFoundError(
                f"OneFormer checkpoint weights not found at: {self.weights_path}"
            )

        demo_dir = os.path.join(self.repo_path, "demo")
        for p in (self.repo_path, demo_dir):
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)

        _ensure_msda_fallback_shim()

        import torch
        from detectron2.config import get_cfg
        from detectron2.data import MetadataCatalog
        from detectron2.projects.deeplab import add_deeplab_config

        from oneformer import (
            add_common_config,
            add_convnext_config,
            add_dinat_config,
            add_oneformer_config,
            add_swin_config,
        )
        from defaults import DefaultPredictor

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(
            f"[INIT] Loading OneFormer Land Use & Cover Model on [{self.device.upper()}]..."
        )
        print(f"       Repo   : {self.repo_path}")
        print(f"       Config : {os.path.basename(self.config_file)}")
        print(f"       Weights: {os.path.basename(self.weights_path)}")

        cfg = get_cfg()
        add_deeplab_config(cfg)
        add_common_config(cfg)
        add_swin_config(cfg)
        add_dinat_config(cfg)
        add_convnext_config(cfg)
        add_oneformer_config(cfg)

        cfg.merge_from_file(self.config_file)
        cfg.MODEL.WEIGHTS = self.weights_path
        cfg.MODEL.DEVICE = self.device

        cfg.MODEL.TEST.SEMANTIC_ON = True
        cfg.MODEL.TEST.INSTANCE_ON = False
        cfg.MODEL.TEST.PANOPTIC_ON = False
        cfg.MODEL.TEST.DETECTION_ON = False
        cfg.MODEL.TEST.SEM_SEG_POSTPROCESSING_BEFORE_INFERENCE = False

        if self.device == "cpu":
            cfg.INPUT.MIN_SIZE_TEST = int(self.config.inference_min_size_cpu)
            cfg.INPUT.MAX_SIZE_TEST = int(self.config.inference_max_size_cpu)
        else:
            cfg.INPUT.MIN_SIZE_TEST = int(self.config.inference_min_size_gpu)
            cfg.INPUT.MAX_SIZE_TEST = int(self.config.inference_max_size_gpu)

        cfg.freeze()

        self.metadata = MetadataCatalog.get(
            cfg.DATASETS.TEST_PANOPTIC[0] if len(cfg.DATASETS.TEST_PANOPTIC) else "__unused"
        )
        try:
            self.predictor = DefaultPredictor(cfg)
        except RuntimeError as exc:
            if "cuda" in str(exc).lower() and self.device != "cpu":
                print(f"[WARNING] CUDA init failed for OneFormer ({exc}); falling back to CPU.")
                self.device = "cpu"
                cfg_cpu = cfg.clone()
                cfg_cpu.defrost()
                cfg_cpu.MODEL.DEVICE = "cpu"
                cfg_cpu.INPUT.MIN_SIZE_TEST = int(self.config.inference_min_size_cpu)
                cfg_cpu.INPUT.MAX_SIZE_TEST = int(self.config.inference_max_size_cpu)
                cfg_cpu.freeze()
                self.predictor = DefaultPredictor(cfg_cpu)
            else:
                raise
        self._is_loaded = True

    def _build_prompt_index(self) -> None:
        """Assemble flat prompt list and category index slices once."""
        texts: List[str] = []
        slices: Dict[str, Tuple[int, int]] = {}
        for cat in CANONICAL_LAND_USE_CATEGORIES:
            prompts = LAND_USE_PROMPTS.get(cat, [])
            start = len(texts)
            texts.extend(prompts)
            slices[cat] = (start, len(texts))

        agri_start = len(texts)
        texts.extend(CROPLAND_PROMPTS)
        self._vlm_prompt_texts = texts
        self._vlm_prompt_slices = slices
        self._vlm_agri_slice = (agri_start, len(texts))

    def _load_vlm_classifier(self) -> None:
        """
        3-tier SOTA zero-shot VLM loader with zero-crash fallbacks:
          Tier 1: Google SigLIP 2 (`google/siglip2-base-patch16-224`)
          Tier 2: OpenAI CLIP (`openai/clip-vit-base-patch32`)
          Tier 3: Offline `oneformer_semantic_fallback`
        """
        self._build_prompt_index()
        mode = str(self.config.classifier_mode).strip().lower()
        if mode == LandUseClassifierMode.ONEFORMER_SEMANTIC.value:
            self.classifier_backend = "oneformer_semantic_fallback"
            self._vlm_loaded = True
            return

        import torch
        from transformers import AutoModel, AutoProcessor

        target_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        candidates: List[Tuple[str, bool]] = []
        if mode == LandUseClassifierMode.CLIP_HYBRID.value:
            candidates.append((self.config.fallback_clip_model_id, False))
        else:
            candidates.append((self.config.siglip_model_id, True))
            candidates.append((self.config.fallback_clip_model_id, False))

        for model_id, is_siglip in candidates:
            try:
                print(
                    f"[INIT] Loading SOTA Zero-Shot Land Use Classifier '{model_id}' on [{target_device.upper()}]..."
                )
                processor = AutoProcessor.from_pretrained(model_id)
                model = AutoModel.from_pretrained(model_id).to(target_device).eval()
                self._vlm_processor = processor
                self._vlm_model = model
                self._vlm_is_siglip = is_siglip
                self._vlm_device = target_device
                self._vlm_loaded = True
                self.classifier_backend = "siglip2" if is_siglip else "clip"
                print(f"[INIT] Zero-Shot Classifier ready ({self.classifier_backend}).")
                return
            except Exception as exc:
                print(
                    f"[WARNING] Could not load VLM '{model_id}' ({exc}). Trying next fallback..."
                )

        print(
            "[WARNING] All VLM downloads/loads unavailable; activating offline 'oneformer_semantic_fallback'."
        )
        self._vlm_model = None
        self._vlm_processor = None
        self._vlm_loaded = True
        self.classifier_backend = "oneformer_semantic_fallback"

    def predict_raw_segmentation(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Execute OneFormer forward pass on a BGR image and return:
          - pred_classes: uint8 array of shape (H, W) with Mapillary Vistas class IDs (0..64)
          - water_prob_map: float32 array of shape (H, W) with `nature--water` (ID 31) probability
        """
        if not self._is_loaded or self.predictor is None:
            self.load_model()

        import torch

        with torch.no_grad():
            try:
                predictions = self.predictor(frame, self.config.task_type)
            except TypeError:
                predictions = self.predictor(frame)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and self.device != "cpu":
                    print("[WARNING] CUDA OOM during OneFormer inference; retrying on CPU...")
                    torch.cuda.empty_cache()
                    self.device = "cpu"
                    self._is_loaded = False
                    self._load_oneformer()
                    predictions = self.predictor(frame, self.config.task_type)
                else:
                    raise

            if isinstance(predictions, dict) and "sem_seg" in predictions:
                sem_seg = predictions["sem_seg"]
                if isinstance(sem_seg, torch.Tensor):
                    pred_classes = (
                        sem_seg.argmax(dim=0).detach().cpu().numpy().astype(np.uint8)
                    )
                    w_ids = sorted(list(self.config.water_class_ids))
                    if w_ids and sem_seg.shape[0] > max(w_ids):
                        if float(sem_seg.min().item()) < 0.0:
                            log_denom = torch.logsumexp(sem_seg, dim=0)
                            if len(w_ids) == 1:
                                w_prob = torch.exp(sem_seg[w_ids[0]] - log_denom)
                            else:
                                w_prob = torch.sum(
                                    torch.exp(sem_seg[w_ids] - log_denom.unsqueeze(0)), dim=0
                                )
                        else:
                            denom = torch.clamp(torch.sum(sem_seg, dim=0), min=1e-6)
                            if len(w_ids) == 1:
                                w_prob = torch.clamp(sem_seg[w_ids[0]] / denom, 0.0, 1.0)
                            else:
                                w_prob = torch.clamp(
                                    torch.sum(sem_seg[w_ids], dim=0) / denom, 0.0, 1.0
                                )
                        water_prob_map = (
                            w_prob.detach().cpu().numpy().astype(np.float32)
                        )
                    else:
                        water_prob_map = None
                else:
                    sem_arr = np.asarray(sem_seg)
                    if sem_arr.ndim == 3:
                        pred_classes = np.argmax(sem_arr, axis=0).astype(np.uint8)
                        water_prob_map = None
                    else:
                        pred_classes = sem_arr.astype(np.uint8)
                        water_prob_map = None
            elif isinstance(predictions, dict) and "pred_classes" in predictions:
                pred_classes = np.asarray(predictions["pred_classes"], dtype=np.uint8)
                water_prob_map = predictions.get("water_prob_map")
            elif isinstance(predictions, np.ndarray):
                pred_classes = predictions.astype(np.uint8)
                water_prob_map = None
            else:
                raise ValueError(
                    "Unexpected output format from OneFormer predictor: expected dict with 'sem_seg'."
                )

        return pred_classes, water_prob_map

    def predict_vlm_land_use_scores(
        self, frame: np.ndarray
    ) -> Tuple[Optional[Dict[str, float]], Optional[List[Tuple[int, int, float]]]]:
        """
        Run SOTA zero-shot classifier (SigLIP 2 / CLIP) across 4 azimuthal 90° crops of the
        360° panorama, returning:
          - `land_use_scores`: Dict mapping Residential/Commercial/Industrial/Agricultural -> score in [0, 1]
          - `quadrant_agri_scores`: List of `(x1, x2, agri_score)` per azimuthal quadrant
        Returns `(None, None)` when running in offline semantic fallback mode or on error.
        """
        if self.custom_vlm_classifier is not None:
            return self.custom_vlm_classifier(frame)

        if not self._vlm_loaded:
            self._load_vlm_classifier()

        if self._vlm_model is None or self._vlm_processor is None:
            return None, None

        crops = extract_azimuthal_quadrant_crops(
            frame_bgr=frame,
            y_top_ratio=self.config.vlm_crop_top_ratio,
            y_bot_ratio=self.config.vlm_crop_bottom_ratio,
            num_views=self.config.vlm_num_views,
        )
        if not crops:
            return None, None

        pil_images = [
            Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
            for _, _, crop_bgr in crops
        ]

        import torch

        try:
            pad_mode = "max_length" if self._vlm_is_siglip else True
            inputs = self._vlm_processor(
                text=self._vlm_prompt_texts,
                images=pil_images,
                padding=pad_mode,
                truncation=True,
                return_tensors="pt",
            ).to(self._vlm_device)

            with torch.no_grad():
                outputs = self._vlm_model(**inputs)
                logits = outputs.logits_per_image  # shape (num_views, num_prompts)
                if self._vlm_is_siglip:
                    probs = torch.sigmoid(logits).detach().cpu().numpy()
                else:
                    # For CLIP, softmax over the 4 land-use prompts subset and separately over agri prompts
                    probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and self._vlm_device != "cpu":
                print("[WARNING] CUDA OOM in VLM classifier; moving VLM to CPU...")
                torch.cuda.empty_cache()
                self._vlm_device = "cpu"
                self._vlm_model = self._vlm_model.to("cpu")
                return self.predict_vlm_land_use_scores(frame)
            logging.warning(f"VLM inference failed; falling back to semantic mode: {exc}")
            return None, None
        except Exception as exc:
            logging.warning(f"VLM inference failed; falling back to semantic mode: {exc}")
            return None, None

        # Aggregate category probabilities across all azimuthal quadrant views
        cat_scores: Dict[str, float] = {}
        for cat, (s_idx, e_idx) in self._vlm_prompt_slices.items():
            sub = probs[:, s_idx:e_idx]
            if self._vlm_is_siglip:
                # Mean across views of the best/mean prompt match for this category
                cat_scores[cat] = float(np.mean(np.max(sub, axis=1)))
            else:
                cat_scores[cat] = float(np.mean(np.sum(sub, axis=1)))

        # Per-quadrant agricultural cropland confidence
        a_s, a_e = self._vlm_agri_slice
        agri_s, agri_e = self._vlm_prompt_slices[CANONICAL_LAND_USE_CATEGORIES[-1]]
        quadrant_agri_scores: List[Tuple[int, int, float]] = []
        for idx, (x1, x2, _) in enumerate(crops):
            q_agri_land = float(np.max(probs[idx, agri_s:agri_e]))
            q_crop = float(np.max(probs[idx, a_s:a_e])) if a_e > a_s else q_agri_land
            if self._vlm_is_siglip:
                q_score = max(q_agri_land, q_crop)
            else:
                # Relative share of agricultural prompts in softmax
                q_score = float(np.sum(probs[idx, agri_s:agri_e]) + np.sum(probs[idx, a_s:a_e]))
            quadrant_agri_scores.append((x1, x2, round(q_score, 4)))

        return cat_scores, quadrant_agri_scores

    def analyze_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Run OneFormer + SOTA VLM inference on a single BGR frame and compute all 6
        Land Use & Land Cover parameters.
        """
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or None.")

        pred_classes, water_prob_map = self.predict_raw_segmentation(frame)
        vlm_scores, quadrant_agri_scores = self.predict_vlm_land_use_scores(frame)

        metrics = compute_frame_land_use_metrics(
            pred_classes=pred_classes,
            water_prob_map=water_prob_map,
            frame_bgr=frame,
            vlm_scores=vlm_scores,
            quadrant_agri_scores=quadrant_agri_scores,
            classifier_backend=self.classifier_backend,
            config=self.config,
        )
        return metrics

    def render_annotated_frame(
        self,
        frame: np.ndarray,
        metrics: Dict[str, Any],
        extra_hud_info: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """
        Render Land Use & Land Cover segmentation overlay, Waterbody/Region boxes,
        ego-vehicle exclusion mask, and the 6-parameter analytics HUD.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        filtered_mask = metrics.get("filtered_lulc_mask")
        alpha = float(self.config.mask_overlay_alpha)

        if filtered_mask is not None and filtered_mask.shape == (h, w):
            color_overlay = np.zeros_like(annotated, dtype=np.uint8)
            # BGR colors for target land-cover classes
            color_overlay[filtered_mask == LULC_ID_IMPERVIOUS] = (155, 110, 75)     # Steel Blue-Grey (Impervious)
            color_overlay[filtered_mask == LULC_ID_BARE_SOIL] = (60, 145, 225)      # Warm Ochre/Terracotta (Bare Soil)
            color_overlay[filtered_mask == LULC_ID_AGRICULTURAL] = (65, 210, 145)   # Golden-Green (Agricultural Cropland)
            color_overlay[filtered_mask == LULC_ID_OPEN_SPACE] = (115, 200, 195)    # Khaki/Tan (Open Space)
            color_overlay[filtered_mask == LULC_ID_WATERBODY] = (255, 210, 30)      # Bright Cyan-Blue (Waterbody)

            active_pixels = np.isin(
                filtered_mask,
                [
                    LULC_ID_IMPERVIOUS,
                    LULC_ID_BARE_SOIL,
                    LULC_ID_AGRICULTURAL,
                    LULC_ID_OPEN_SPACE,
                    LULC_ID_WATERBODY,
                ],
            )
            if np.any(active_pixels):
                blended = cv2.addWeighted(annotated, 1.0 - alpha, color_overlay, alpha, 0)
                annotated[active_pixels] = blended[active_pixels]

        # Draw Ego-Vehicle exclusion polygon
        ego_poly = metrics.get("ego_polygon")
        if ego_poly is not None and len(ego_poly) >= 3:
            ego_overlay = annotated.copy()
            cv2.fillPoly(ego_overlay, [ego_poly], (20, 20, 20))
            cv2.addWeighted(ego_overlay, 0.45, annotated, 0.55, 0, annotated)
            cv2.polylines(annotated, [ego_poly], True, (90, 90, 90), 2)

        # Draw Horizon Reference Line
        cv2.line(annotated, (0, h // 2), (w, h // 2), (200, 200, 200), 1, cv2.LINE_AA)

        # Draw Detected Land Cover Region Boxes (Waterbody, Agricultural, Bare Soil, Open Space)
        region_colors = {
            "waterbody": (255, 210, 30),
            "agricultural_cropland": (65, 210, 145),
            "bare_soil": (60, 145, 225),
            "open_space": (115, 200, 195),
        }
        for reg in metrics.get("regions", []):
            x1, y1, x2, y2 = [int(v) for v in reg["box"]]
            r_type = reg.get("land_cover_type", "region")
            conf = float(reg.get("confidence", 0.0))
            col = region_colors.get(r_type, (200, 200, 200))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), col, 2)
            lbl = f"{r_type.replace('_', ' ').title()} ({conf:.0%})"
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ly = max(y1, th + 8)
            cv2.rectangle(annotated, (x1, ly - th - 6), (x1 + tw + 6, ly), col, -1)
            cv2.putText(
                annotated,
                lbl,
                (x1 + 3, ly - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (15, 15, 15),
                1,
                cv2.LINE_AA,
            )

        # Draw Top-Left Analytics HUD
        hud_w = min(740, w - 20)
        hud_h = 185
        hud_bg = annotated.copy()
        cv2.rectangle(hud_bg, (12, 12), (12 + hud_w, 12 + hud_h), (18, 20, 24), -1)
        cv2.addWeighted(hud_bg, 0.80, annotated, 0.20, 0, annotated)
        cv2.rectangle(annotated, (12, 12), (12 + hud_w, 12 + hud_h), (255, 195, 70), 1)

        backend_tag = metrics.get("classifier_backend", "siglip2")
        title = f"LAND USE & LAND COVER ANALYTICS (OneFormer + {backend_tag.upper()})"
        if extra_hud_info and extra_hud_info.get("timestamp"):
            title += f" | TS: {extra_hud_info['timestamp']}"

        line1 = (
            f"Dominant Land Use       : {metrics.get('dominant_land_use', 'N/A')} "
            f"({metrics.get('dominant_land_use_confidence', 0.0):.0%})"
        )
        line2 = (
            f"Impervious Surface      : {metrics.get('impervious_surface_pct', 0.0):.2f}%  "
            f"[Non-Sky: {metrics.get('impervious_non_sky_pct', 0.0):.2f}%]"
        )
        line3 = (
            f"Bare Soil: {metrics.get('bare_soil_pct', 0.0):.2f}%  |  "
            f"Agricultural (Rural): {metrics.get('agricultural_land_cover_pct', 0.0):.2f}%  |  "
            f"Open Space: {metrics.get('open_space_pct', 0.0):.2f}%"
        )
        line4 = (
            f"Waterbody: {metrics.get('waterbody', 'No')} "
            f"({metrics.get('waterbody_pixels', 0):,} px)  |  "
            f"Impervious Px: {metrics.get('impervious_pixels', 0):,}  |  "
            f"Valid Px: {metrics.get('valid_pixels', 0):,}"
        )

        cv2.putText(
            annotated, title, (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (90, 225, 255), 2, cv2.LINE_AA
        )
        cv2.putText(
            annotated, line1, (24, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (120, 255, 180), 1, cv2.LINE_AA
        )
        cv2.putText(
            annotated, line2, (24, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 235, 130), 1, cv2.LINE_AA
        )
        cv2.putText(
            annotated, line3, (24, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (225, 230, 235), 1, cv2.LINE_AA
        )
        cv2.putText(
            annotated, line4, (24, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 195, 205), 1, cv2.LINE_AA
        )

        return annotated

    def process_single_image(
        self,
        image_path: str,
        output_path: str,
        meta: Optional[Dict[str, Any]] = None,
        frame_arr: Optional[np.ndarray] = None,
        save_media: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """
        Analyze a single stitched 360° image (from disk or in-memory array), optionally
        save annotated image & JSON metadata, and return a standardized result dictionary.
        """
        if frame_arr is not None:
            frame = frame_arr.copy()
        else:
            if not image_path or not os.path.exists(image_path):
                logging.error(f"Input image does not exist: {image_path}")
                return None
            frame = cv2.imread(image_path)
            if frame is None:
                logging.error(f"Failed to read image: {image_path}")
                return None

        metrics = self.analyze_frame(frame)

        extra_hud = {}
        if meta and isinstance(meta, dict):
            if meta.get("target_timestamp"):
                extra_hud["timestamp"] = str(meta["target_timestamp"])

        if save_media and output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            annotated = self.render_annotated_frame(frame, metrics, extra_hud_info=extra_hud)
            cv2.imwrite(output_path, annotated)

        generic_counts = {
            "Impervious surface fraction": {
                "value": metrics["impervious_surface_pct"],
                "unit": "%",
                "avg_confidence": 1.0,
            },
            "Dominant land use": {
                "value": metrics["dominant_land_use"],
                "unit": "Category",
                "avg_confidence": metrics["dominant_land_use_confidence"],
            },
            "Bare soil fraction": {
                "value": metrics["bare_soil_pct"],
                "unit": "%",
                "avg_confidence": 1.0,
            },
            "Agricultural land cover (Rural)": {
                "value": metrics["agricultural_land_cover_pct"],
                "unit": "%",
                "avg_confidence": metrics["dominant_land_use_confidence"],
            },
            "Open space": {
                "value": metrics["open_space_pct"],
                "unit": "%",
                "avg_confidence": 1.0,
            },
            "Waterbody": {
                "value": metrics["waterbody"],
                "unit": "Binary",
                "avg_confidence": metrics["waterbody_breakdown"]["waterbody_conf"]
                if metrics["waterbody"] == "Yes"
                else 1.0,
            },
        }

        result_payload = {
            "source_image": os.path.basename(image_path) if image_path else "in_memory_frame.jpg",
            "metadata": meta or {},
            "impervious_surface_pct": metrics["impervious_surface_pct"],
            "impervious_surface_str": metrics["impervious_surface_str"],
            "impervious_non_sky_pct": metrics["impervious_non_sky_pct"],
            "impervious_breakdown": metrics["impervious_breakdown"],
            "dominant_land_use": metrics["dominant_land_use"],
            "dominant_land_use_confidence": metrics["dominant_land_use_confidence"],
            "dominant_land_use_probs": metrics["dominant_land_use_probs"],
            "classifier_backend": metrics["classifier_backend"],
            "bare_soil_pct": metrics["bare_soil_pct"],
            "bare_soil_str": metrics["bare_soil_str"],
            "bare_soil_pixels": metrics["bare_soil_pixels"],
            "agricultural_land_cover_pct": metrics["agricultural_land_cover_pct"],
            "agricultural_land_cover_str": metrics["agricultural_land_cover_str"],
            "agricultural_pixels": metrics["agricultural_pixels"],
            "open_space_pct": metrics["open_space_pct"],
            "open_space_str": metrics["open_space_str"],
            "open_space_pixels": metrics["open_space_pixels"],
            "waterbody": metrics["waterbody"],
            "waterbody_breakdown": metrics["waterbody_breakdown"],
            "waterbody_pixels": metrics["waterbody_pixels"],
            "impervious_pixels": metrics["impervious_pixels"],
            "building_pixels": metrics["building_pixels"],
            "road_concrete_pixels": metrics["road_concrete_pixels"],
            "valid_pixels": metrics["valid_pixels"],
            "generic_counts": generic_counts,
            "regions": metrics["regions"],
        }

        if save_media and output_path:
            json_out = os.path.splitext(output_path)[0] + ".json"
            try:
                with open(json_out, "w", encoding="utf-8") as f:
                    json.dump(result_payload, f, indent=4)
            except PermissionError:
                import time

                base, ext = os.path.splitext(json_out)
                alt_json = f"{base}_{int(time.time())}{ext}"
                with open(alt_json, "w", encoding="utf-8") as f:
                    json.dump(result_payload, f, indent=4)

        return result_payload
