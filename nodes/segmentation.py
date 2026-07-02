"""
SAM3 Segmentation and Grounding nodes

SAM3Grounding - Text-based object detection ("find all dogs")
SAM3Segmentation - Click-based interactive segmentation ("segment what I clicked")

This node uses ComfyUI's model_management for GPU/CPU handling.
"""
import logging
import torch
import numpy as np
import gc

import comfy.utils

log = logging.getLogger("sam3")

from comfy_api.latest import io

from .utils import (
    comfy_image_to_pil,
    pil_to_comfy_image,
    masks_to_comfy_mask,
    visualize_masks_on_image,
    tensor_to_list,
)


class SAM3Grounding(io.ComfyNode):
    """
    Text-based grounding detection using SAM3.

    Use this node to find objects matching a text description (e.g., "dog", "person in red").
    Returns all matching objects sorted by confidence score.

    Inputs:
      - text_prompt: Natural language description of what to find
      - positive_boxes: Optional boxes to focus detection on specific regions
      - negative_boxes: Optional boxes to exclude regions from detection
      - confidence_threshold: Minimum score to include detections
      - max_detections: Limit number of results (-1 for all)

    For click-based segmentation (segment exactly where you click), use SAM3Segmentation instead.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SAM3Grounding",
            display_name="Speech Bubble Detector",
            category="Speech Bubble/SAM3",
            inputs=[
                io.Custom("SAM3_MODEL_CONFIG").Input("sam3_model_config",
                                              tooltip="SAM3 model config from LoadSAM3Model node"),
                io.Image.Input("image",
                               tooltip="Input image to perform segmentation on"),
                io.Float.Input("confidence_threshold", default=0.2, min=0.0, max=1.0, step=0.01,
                               tooltip="Minimum confidence score to keep detections. Lower threshold (0.2) works better with SAM3's presence scoring"),
                io.String.Input("text_prompt", default="", multiline=False, optional=True,
                                tooltip="Describe what to segment using natural language (e.g., 'person', 'cat', 'red car', 'shoes')"),
                io.Custom("SAM3_BOXES_PROMPT").Input("positive_boxes", optional=True,
                                                     tooltip="Optional box prompts to focus detection on specific regions. Connect from SAM3CombineBoxes node."),
                io.Custom("SAM3_BOXES_PROMPT").Input("negative_boxes", optional=True,
                                                     tooltip="Optional box prompts to exclude specific regions from detection. Connect from SAM3CombineBoxes node."),
                io.Int.Input("max_detections", default=-1, min=-1, max=100, step=1, optional=True,
                             tooltip="Maximum number of detections to return (-1 for all)"),
                io.Int.Input("region_padding", default=0, min=0, max=512, step=1, optional=True,
                             tooltip="Extra pixels added around each positive box for crop-lock mode."),
            ],
            outputs=[
                io.Mask.Output(display_name="masks"),
                io.Image.Output(display_name="visualization"),
                io.String.Output(display_name="boxes"),
                io.String.Output(display_name="scores"),
            ],
        )

    @classmethod
    def execute(cls, sam3_model_config, image, confidence_threshold=0.2,
                text_prompt="", positive_boxes=None, negative_boxes=None,
                max_detections=-1, region_padding=0):
        """
        Perform SAM3 grounding with text prompts
        """
        from ._model_cache import get_or_build_model
        import comfy.model_management

        sam3_model = get_or_build_model(sam3_model_config)
        comfy.model_management.load_models_gpu([sam3_model])

        processor = sam3_model.processor
        device = sam3_model.current_device

        if hasattr(processor, 'sync_device_with_model'):
            processor.sync_device_with_model()
        elif hasattr(processor, 'device') and str(processor.device) != str(device):
            processor.device = str(device)

        log.info("Running text-based detection")
        if text_prompt:
            log.info(f"  Text prompt: '{text_prompt}'")
        if positive_boxes:
            log.info(f"  Positive boxes: {len(positive_boxes['boxes'])}")
        if negative_boxes:
            log.info(f"  Negative boxes: {len(negative_boxes['boxes'])}")
        log.info(f"Confidence threshold: {confidence_threshold}")
        log.info(f"Region padding: {region_padding}px")

        # Convert ComfyUI image to PIL
        pil_image = comfy_image_to_pil(image)
        img_w, img_h = pil_image.size
        log.info(f"Image size: {pil_image.size}")

        result = cls._segment_grounding(
            sam3_model, pil_image, img_w, img_h, confidence_threshold, text_prompt,
            positive_boxes, negative_boxes, max_detections, region_padding
        )

        return result

    @staticmethod
    def _norm_box_to_xyxy(box, img_w, img_h):
        """Convert SAM3 normalized [center_x, center_y, width, height] box to pixel xyxy."""
        cx, cy, bw, bh = [float(v) for v in box]
        x1 = int(round((cx - bw / 2.0) * img_w))
        y1 = int(round((cy - bh / 2.0) * img_h))
        x2 = int(round((cx + bw / 2.0) * img_w))
        y2 = int(round((cy + bh / 2.0) * img_h))
        x1 = max(0, min(img_w - 1, x1))
        y1 = max(0, min(img_h - 1, y1))
        x2 = max(1, min(img_w, x2))
        y2 = max(1, min(img_h, y2))
        if x2 <= x1:
            x2 = min(img_w, x1 + 1)
        if y2 <= y1:
            y2 = min(img_h, y1 + 1)
        return x1, y1, x2, y2

    @staticmethod
    def _segment_grounding(sam3_model, pil_image, img_w, img_h, confidence_threshold, text_prompt,
                           positive_boxes, negative_boxes, max_detections, region_padding=0):
        """
        Grounding mode.

        PATCHED CROP-LOCK BEHAVIOR:
        If text_prompt and positive_boxes are provided, text grounding is run separately inside
        each positive box crop. SAM3 cannot see the rest of the image, so detections are locked
        to the user's regions. Crop masks are pasted back into the full image size.

        If no positive_boxes are provided, falls back to the original global SAM3 Text Segmentation.
        """
        import comfy.model_management
        import json

        has_positive_boxes = (
            positive_boxes is not None
            and isinstance(positive_boxes, dict)
            and len(positive_boxes.get('boxes', [])) > 0
        )

        if text_prompt and text_prompt.strip() and has_positive_boxes:
            return SAM3Grounding._segment_grounding_crop_locked(
                sam3_model, pil_image, img_w, img_h, confidence_threshold, text_prompt,
                positive_boxes, max_detections, region_padding
            )

        # Original global behavior when there are no positive boxes or no text prompt.
        processor = sam3_model.processor

        processor.set_confidence_threshold(confidence_threshold)
        state = processor.set_image(pil_image)

        if text_prompt and text_prompt.strip():
            log.info("Adding text prompt...")
            state = processor.set_text_prompt(text_prompt.strip(), state)

        all_boxes = []
        all_box_labels = []

        if positive_boxes is not None and len(positive_boxes['boxes']) > 0:
            all_boxes.extend(positive_boxes['boxes'])
            all_box_labels.extend(positive_boxes['labels'])

        if negative_boxes is not None and len(negative_boxes['boxes']) > 0:
            all_boxes.extend(negative_boxes['boxes'])
            all_box_labels.extend(negative_boxes['labels'])

        if len(all_boxes) > 0:
            log.info(f"Adding {len(all_boxes)} box prompts...")
            state = processor.add_multiple_box_prompts(all_boxes, all_box_labels, state)

        masks = state.get("masks", None)
        boxes = state.get("boxes", None)
        scores = state.get("scores", None)

        if masks is None or len(masks) == 0:
            log.info(f"No detections found for prompt: '{text_prompt}' at threshold {confidence_threshold}")
            empty_mask = torch.zeros(1, img_h, img_w)
            del state
            gc.collect()
            comfy.model_management.soft_empty_cache()
            return io.NodeOutput(empty_mask, pil_to_comfy_image(pil_image), "[]", "[]")

        log.info(f"Found {len(masks)} detections above threshold {confidence_threshold}")

        if scores is not None and len(scores) > 0:
            log.info(f"Sorting {len(scores)} detections by score...")
            sorted_indices = torch.argsort(scores, descending=True)
            masks = masks[sorted_indices]
            boxes = boxes[sorted_indices] if boxes is not None else None
            scores = scores[sorted_indices] if scores is not None else None

        if max_detections > 0 and len(masks) > max_detections:
            log.info(f"Limiting to top {max_detections} detections")
            masks = masks[:max_detections]
            boxes = boxes[:max_detections] if boxes is not None else None
            scores = scores[:max_detections] if scores is not None else None

        comfy_masks = masks_to_comfy_mask(masks)

        log.info("Creating visualization...")
        vis_image = visualize_masks_on_image(pil_image, masks, boxes, scores, alpha=0.5)
        vis_tensor = pil_to_comfy_image(vis_image)

        boxes_list = tensor_to_list(boxes) if boxes is not None else []
        scores_list = tensor_to_list(scores) if scores is not None else []
        boxes_json = json.dumps(boxes_list, indent=2)
        scores_json = json.dumps(scores_list, indent=2)

        log.info(f"Detection complete: {len(comfy_masks)} masks")

        del state
        gc.collect()
        comfy.model_management.soft_empty_cache()

        return io.NodeOutput(comfy_masks, vis_tensor, boxes_json, scores_json)

    @staticmethod
    def _segment_grounding_crop_locked(sam3_model, pil_image, img_w, img_h, confidence_threshold,
                                       text_prompt, positive_boxes, max_detections, region_padding=0):
        """Run text grounding inside each positive box crop and paste masks back to full image."""
        import comfy.model_management
        import json
        import torch.nn.functional as F

        processor = sam3_model.processor
        processor.set_confidence_threshold(confidence_threshold)

        full_masks = []
        full_boxes = []
        full_scores = []

        input_boxes = positive_boxes.get('boxes', [])
        input_labels = positive_boxes.get('labels', [True] * len(input_boxes))
        positive_input_boxes = [b for b, lbl in zip(input_boxes, input_labels) if bool(lbl)]

        log.info(
            f"CROP-LOCK mode: running Speech Bubble Detector only inside "
            f"{len(positive_input_boxes)} positive box region(s), region_padding={region_padding}px"
        )

        for region_index, box in enumerate(positive_input_boxes):
            x1, y1, x2, y2 = SAM3Grounding._norm_box_to_xyxy(box, img_w, img_h)

            # Extra crop-lock padding. This is independent from the JSON helper node padding,
            # so users can expand search regions directly inside SAM3 Text Segmentation.
            pad = int(region_padding or 0)
            if pad > 0:
                x1 = max(0, x1 - pad)
                y1 = max(0, y1 - pad)
                x2 = min(img_w, x2 + pad)
                y2 = min(img_h, y2 + pad)

            crop_w = max(1, x2 - x1)
            crop_h = max(1, y2 - y1)

            log.info(f"  Region {region_index + 1}: crop xyxy=({x1}, {y1}, {x2}, {y2}), size={crop_w}x{crop_h}")

            crop_image = pil_image.crop((x1, y1, x2, y2))
            state = processor.set_image(crop_image)
            state = processor.set_text_prompt(text_prompt.strip(), state)

            masks = state.get("masks", None)
            boxes = state.get("boxes", None)
            scores = state.get("scores", None)

            if masks is None or len(masks) == 0:
                log.info(f"  Region {region_index + 1}: no detections")
                del state
                continue

            if scores is not None and len(scores) > 0:
                sorted_indices = torch.argsort(scores, descending=True)
                masks = masks[sorted_indices]
                boxes = boxes[sorted_indices] if boxes is not None else None
                scores = scores[sorted_indices] if scores is not None else None

            for i in range(len(masks)):
                mask = masks[i]
                while mask.ndim > 2:
                    mask = mask.squeeze(0)

                if mask.shape[0] != crop_h or mask.shape[1] != crop_w:
                    mask = F.interpolate(mask[None, None].float(), size=(crop_h, crop_w), mode='nearest')[0, 0]
                else:
                    mask = mask.float()

                full_mask = torch.zeros((img_h, img_w), dtype=mask.dtype, device=mask.device)
                full_mask[y1:y2, x1:x2] = torch.maximum(full_mask[y1:y2, x1:x2], mask)
                full_masks.append(full_mask)

                if boxes is not None and len(boxes) > i:
                    b = boxes[i].detach().float().clone()
                    # Boxes from SAM3 visualization are pixel xyxy in crop coordinates.
                    b[0] = b[0] + x1
                    b[1] = b[1] + y1
                    b[2] = b[2] + x1
                    b[3] = b[3] + y1
                    b[0::2] = torch.clamp(b[0::2], 0, img_w)
                    b[1::2] = torch.clamp(b[1::2], 0, img_h)
                    full_boxes.append(b)
                else:
                    # Fallback visualization box is the input region.
                    full_boxes.append(torch.tensor([x1, y1, x2, y2], dtype=torch.float32, device=mask.device))

                if scores is not None and len(scores) > i:
                    full_scores.append(scores[i].detach().float())
                else:
                    full_scores.append(torch.tensor(1.0, dtype=torch.float32, device=mask.device))

            del state

        if len(full_masks) == 0:
            log.info(f"CROP-LOCK: no detections found inside provided regions for prompt: '{text_prompt}'")
            empty_mask = torch.zeros(1, img_h, img_w)
            gc.collect()
            comfy.model_management.soft_empty_cache()
            return io.NodeOutput(empty_mask, pil_to_comfy_image(pil_image), "[]", "[]")

        masks = torch.stack(full_masks, dim=0)
        boxes = torch.stack(full_boxes, dim=0) if len(full_boxes) > 0 else None
        scores = torch.stack(full_scores, dim=0) if len(full_scores) > 0 else None

        if scores is not None and len(scores) > 0:
            sorted_indices = torch.argsort(scores, descending=True)
            masks = masks[sorted_indices]
            boxes = boxes[sorted_indices] if boxes is not None else None
            scores = scores[sorted_indices]

        if max_detections > 0 and len(masks) > max_detections:
            log.info(f"CROP-LOCK: limiting to top {max_detections} detections")
            masks = masks[:max_detections]
            boxes = boxes[:max_detections] if boxes is not None else None
            scores = scores[:max_detections] if scores is not None else None

        comfy_masks = masks_to_comfy_mask(masks)

        log.info("CROP-LOCK: creating visualization...")
        vis_image = visualize_masks_on_image(pil_image, masks, boxes, scores, alpha=0.5)
        vis_tensor = pil_to_comfy_image(vis_image)

        boxes_list = tensor_to_list(boxes) if boxes is not None else []
        scores_list = tensor_to_list(scores) if scores is not None else []
        boxes_json = json.dumps(boxes_list, indent=2)
        scores_json = json.dumps(scores_list, indent=2)

        log.info(f"CROP-LOCK detection complete: {len(comfy_masks)} mask(s)")

        gc.collect()
        comfy.model_management.soft_empty_cache()

        return io.NodeOutput(comfy_masks, vis_tensor, boxes_json, scores_json)


class SAM3CreateBox(io.ComfyNode):
    """
    Helper node to create a box prompt visually

    Use sliders to define a bounding box for refinement.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SAM3CreateBox",
            display_name="SAM3 Create Box",
            category="SAM3/prompts",
            inputs=[
                io.Float.Input("center_x", default=0.5, min=0.0, max=1.0, step=0.01,
                               display_mode="slider", tooltip="Box center X (normalized 0-1)"),
                io.Float.Input("center_y", default=0.5, min=0.0, max=1.0, step=0.01,
                               display_mode="slider", tooltip="Box center Y (normalized 0-1)"),
                io.Float.Input("width", default=0.3, min=0.0, max=1.0, step=0.01,
                               display_mode="slider", tooltip="Box width (normalized 0-1)"),
                io.Float.Input("height", default=0.3, min=0.0, max=1.0, step=0.01,
                               display_mode="slider", tooltip="Box height (normalized 0-1)"),
                io.Boolean.Input("is_positive", default=True,
                                 tooltip="True for positive (include), False for negative (exclude)"),
            ],
            outputs=[
                io.Custom("SAM3_BOX_PROMPT").Output(display_name="box_prompt"),
            ],
        )

    @classmethod
    def execute(cls, center_x, center_y, width, height, is_positive):
        """Create a box prompt"""
        box_prompt = {
            "box": [center_x, center_y, width, height],
            "label": is_positive
        }
        return io.NodeOutput(box_prompt)


class SAM3CreatePoint(io.ComfyNode):
    """
    Helper node to create a point prompt visually

    Use sliders to define a point for refinement.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SAM3CreatePoint",
            display_name="SAM3 Create Point",
            category="SAM3/prompts",
            inputs=[
                io.Float.Input("x", default=0.5, min=0.0, max=1.0, step=0.01,
                               display_mode="slider", tooltip="Point X (normalized 0-1)"),
                io.Float.Input("y", default=0.5, min=0.0, max=1.0, step=0.01,
                               display_mode="slider", tooltip="Point Y (normalized 0-1)"),
                io.Boolean.Input("is_foreground", default=True,
                                 tooltip="True for foreground, False for background"),
            ],
            outputs=[
                io.Custom("SAM3_POINT_PROMPT").Output(display_name="point_prompt"),
            ],
        )

    @classmethod
    def execute(cls, x, y, is_foreground):
        """Create a point prompt"""
        point_prompt = {
            "point": [x, y],
            "label": 1 if is_foreground else 0
        }
        return io.NodeOutput(point_prompt)


class SAM3CombineBoxes(io.ComfyNode):
    """
    Combine multiple box prompts into a single input

    Connect multiple SAM3CreateBox nodes to combine them.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SAM3CombineBoxes",
            display_name="SAM3 Combine Boxes",
            category="SAM3/prompts",
            inputs=[
                io.Custom("SAM3_BOX_PROMPT").Input("box_1", optional=True,
                                                   tooltip="Connect box prompts from SAM3CreateBox nodes. Combines multiple boxes into a single prompt for SAM3Segmentation."),
                io.Custom("SAM3_BOX_PROMPT").Input("box_2", optional=True,
                                                   tooltip="Connect box prompts from SAM3CreateBox nodes. Combines multiple boxes into a single prompt for SAM3Segmentation."),
                io.Custom("SAM3_BOX_PROMPT").Input("box_3", optional=True,
                                                   tooltip="Connect box prompts from SAM3CreateBox nodes. Combines multiple boxes into a single prompt for SAM3Segmentation."),
                io.Custom("SAM3_BOX_PROMPT").Input("box_4", optional=True,
                                                   tooltip="Connect box prompts from SAM3CreateBox nodes. Combines multiple boxes into a single prompt for SAM3Segmentation."),
                io.Custom("SAM3_BOX_PROMPT").Input("box_5", optional=True,
                                                   tooltip="Connect box prompts from SAM3CreateBox nodes. Combines multiple boxes into a single prompt for SAM3Segmentation."),
            ],
            outputs=[
                io.Custom("SAM3_BOXES_PROMPT").Output(display_name="boxes_prompt"),
            ],
        )

    @classmethod
    def execute(cls, **kwargs):
        """Combine multiple box prompts"""
        boxes = []
        labels = []

        for i in range(1, 6):
            box_key = f"box_{i}"
            if box_key in kwargs and kwargs[box_key] is not None:
                box_data = kwargs[box_key]
                boxes.append(box_data["box"])
                labels.append(box_data["label"])

        combined = {
            "boxes": boxes,
            "labels": labels
        }
        return io.NodeOutput(combined)


class SAM3CombinePoints(io.ComfyNode):
    """
    Combine multiple point prompts into a single input

    Connect multiple SAM3CreatePoint nodes to combine them.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SAM3CombinePoints",
            display_name="SAM3 Combine Points",
            category="SAM3/prompts",
            inputs=[
                io.Custom("SAM3_POINT_PROMPT").Input("point_1", optional=True,
                                                     tooltip="Connect point prompts from SAM3CreatePoint nodes. Combines multiple points into a single prompt for SAM3Segmentation."),
                io.Custom("SAM3_POINT_PROMPT").Input("point_2", optional=True,
                                                     tooltip="Connect point prompts from SAM3CreatePoint nodes. Combines multiple points into a single prompt for SAM3Segmentation."),
                io.Custom("SAM3_POINT_PROMPT").Input("point_3", optional=True,
                                                     tooltip="Connect point prompts from SAM3CreatePoint nodes. Combines multiple points into a single prompt for SAM3Segmentation."),
                io.Custom("SAM3_POINT_PROMPT").Input("point_4", optional=True,
                                                     tooltip="Connect point prompts from SAM3CreatePoint nodes. Combines multiple points into a single prompt for SAM3Segmentation."),
                io.Custom("SAM3_POINT_PROMPT").Input("point_5", optional=True,
                                                     tooltip="Connect point prompts from SAM3CreatePoint nodes. Combines multiple points into a single prompt for SAM3Segmentation."),
                io.Custom("SAM3_POINT_PROMPT").Input("point_6", optional=True,
                                                     tooltip="Connect point prompts from SAM3CreatePoint nodes. Combines multiple points into a single prompt for SAM3Segmentation."),
                io.Custom("SAM3_POINT_PROMPT").Input("point_7", optional=True,
                                                     tooltip="Connect point prompts from SAM3CreatePoint nodes. Combines multiple points into a single prompt for SAM3Segmentation."),
                io.Custom("SAM3_POINT_PROMPT").Input("point_8", optional=True,
                                                     tooltip="Connect point prompts from SAM3CreatePoint nodes. Combines multiple points into a single prompt for SAM3Segmentation."),
                io.Custom("SAM3_POINT_PROMPT").Input("point_9", optional=True,
                                                     tooltip="Connect point prompts from SAM3CreatePoint nodes. Combines multiple points into a single prompt for SAM3Segmentation."),
                io.Custom("SAM3_POINT_PROMPT").Input("point_10", optional=True,
                                                     tooltip="Connect point prompts from SAM3CreatePoint nodes. Combines multiple points into a single prompt for SAM3Segmentation."),
            ],
            outputs=[
                io.Custom("SAM3_POINTS_PROMPT").Output(display_name="points_prompt"),
            ],
        )

    @classmethod
    def execute(cls, **kwargs):
        """Combine multiple point prompts"""
        points = []
        labels = []

        for i in range(1, 11):
            point_key = f"point_{i}"
            if point_key in kwargs and kwargs[point_key] is not None:
                point_data = kwargs[point_key]
                points.append(point_data["point"])
                labels.append(point_data["label"])

        combined = {
            "points": points,
            "labels": labels
        }
        return io.NodeOutput(combined)


class SAM3Segmentation(io.ComfyNode):
    """
    Click-based interactive segmentation using SAM3.

    Use this node to segment exactly at the provided point/box locations.
    This is the standard "click to segment" behavior like SAM2.

    For text-based detection (find all "dogs"), use SAM3Grounding instead.

    Requires model loaded with enable_inst_interactivity=True.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SAM3Segmentation",
            display_name="SAM3 Point Segmentation",
            category="SAM3",
            inputs=[
                io.Custom("SAM3_MODEL_CONFIG").Input("sam3_model_config",
                                              tooltip="SAM3 model config from LoadSAM3Model node"),
                io.Image.Input("image",
                               tooltip="Input image to perform segmentation on"),
                io.Custom("SAM3_POINTS_PROMPT").Input("positive_points", optional=True,
                                                      tooltip="Foreground points - segment objects at these locations. Connect from SAM3CombinePoints or SAM3PointCollector."),
                io.Custom("SAM3_POINTS_PROMPT").Input("negative_points", optional=True,
                                                      tooltip="Background points - exclude these areas from segmentation. Connect from SAM3CombinePoints or SAM3PointCollector."),
                io.Custom("SAM3_BOXES_PROMPT").Input("box", optional=True,
                                                     tooltip="Box prompt to constrain segmentation region. Only first box is used. Connect from SAM3CombineBoxes."),
                io.Int.Input("refinement_iterations", default=0, min=0, max=10, optional=True,
                             tooltip="Number of refinement passes. Each pass feeds the mask back for cleaner edges."),
                io.Boolean.Input("use_multimask", default=True, optional=True,
                                 tooltip="If True, generates 3 mask candidates at different granularities (subpart/part/whole). Better for ambiguous single clicks. If False, generates single mask directly - faster, good for multiple points."),
                io.Boolean.Input("output_best_mask", default=True, optional=True,
                                 tooltip="If True, automatically selects the highest-scoring mask. If False, outputs all mask candidates (3 if use_multimask=True) so you can choose."),
            ],
            outputs=[
                io.Mask.Output(display_name="mask"),
                io.Mask.Output(display_name="mask_logits"),
                io.Image.Output(display_name="visualization"),
                io.String.Output(display_name="boxes"),
                io.String.Output(display_name="scores"),
            ],
        )

    @classmethod
    def execute(cls, sam3_model_config, image, positive_points=None, negative_points=None,
                box=None, refinement_iterations=0, use_multimask=True, output_best_mask=True):
        """
        Perform SAM2-style interactive segmentation at point/box locations.
        """
        import json
        from ._model_cache import get_or_build_model
        import comfy.model_management

        sam3_model = get_or_build_model(sam3_model_config)
        comfy.model_management.load_models_gpu([sam3_model])

        processor = sam3_model.processor
        model = processor.model

        if hasattr(processor, 'sync_device_with_model'):
            processor.sync_device_with_model()

        # Check if interactive predictor is available
        if model.inst_interactive_predictor is None:
            log.error("inst_interactive_predictor not available")
            log.error("Make sure LoadSAM3Model was loaded with enable_inst_interactivity=True")
            pil_image = comfy_image_to_pil(image)
            img_w, img_h = pil_image.size
            empty_mask = torch.zeros(1, img_h, img_w)
            empty_logits = torch.zeros(1, 256, 256)  # low-res placeholder
            return io.NodeOutput(empty_mask, empty_logits, pil_to_comfy_image(pil_image), "[]", "[]")

        log.info("Using click-based interactive segmentation")

        # Convert ComfyUI image to PIL
        pil_image = comfy_image_to_pil(image)
        img_w, img_h = pil_image.size
        log.info(f"Image size: {pil_image.size}")

        # Set image and get backbone features
        state = processor.set_image(pil_image)

        # Debug: check if sam2_backbone_out exists
        backbone_out = state.get("backbone_out", {})
        if "sam2_backbone_out" in backbone_out:
            log.info("sam2_backbone_out is available")
        else:
            log.warning("sam2_backbone_out NOT available")
            log.warning(f"  backbone_out keys: {list(backbone_out.keys())}")

        # Collect all points
        all_points = []
        all_point_labels = []

        if positive_points is not None and len(positive_points.get('points', [])) > 0:
            for pt in positive_points['points']:
                # Convert normalized [0,1] to pixel coordinates
                px = pt[0] * img_w
                py = pt[1] * img_h
                all_points.append([px, py])
                all_point_labels.append(1)  # foreground
            log.info(f"Added {len(positive_points['points'])} positive points")

        if negative_points is not None and len(negative_points.get('points', [])) > 0:
            for pt in negative_points['points']:
                px = pt[0] * img_w
                py = pt[1] * img_h
                all_points.append([px, py])
                all_point_labels.append(0)  # background
            log.info(f"Added {len(negative_points['points'])} negative points")

        # Collect box (use first box if provided)
        box_array = None
        if box is not None and len(box.get('boxes', [])) > 0:
            b = box['boxes'][0]
            # Convert from center format [cx, cy, w, h] to corner format [x1, y1, x2, y2]
            cx, cy, w, h = b
            x1 = (cx - w/2) * img_w
            y1 = (cy - h/2) * img_h
            x2 = (cx + w/2) * img_w
            y2 = (cy + h/2) * img_h
            box_array = np.array([x1, y1, x2, y2])
            log.info(f"Box: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")

        # Prepare point arrays for predict_inst
        point_coords = np.array(all_points) if all_points else None
        point_labels = np.array(all_point_labels) if all_point_labels else None

        if point_coords is not None:
            log.info(f"Points: {len(point_coords)}")
            log.info(f"  Coords: {point_coords.tolist()}")
            log.info(f"  Labels: {point_labels.tolist()}")

        if point_coords is None and box_array is None:
            log.error("No prompts provided. Provide points or box.")
            empty_mask = torch.zeros(1, img_h, img_w)
            empty_logits = torch.zeros(1, 256, 256)
            return io.NodeOutput(empty_mask, empty_logits, pil_to_comfy_image(pil_image), "[]", "[]")

        # Call predict_inst which uses inst_interactive_predictor
        masks_np, scores_np, low_res_masks = model.predict_inst(
            state,
            point_coords=point_coords,
            point_labels=point_labels,
            box=box_array,
            mask_input=None,
            multimask_output=use_multimask,
            normalize_coords=True,  # Input is pixel coords, transform to model space
        )

        # Refinement iterations - feed mask back for cleaner edges
        if refinement_iterations > 0:
            pbar = comfy.utils.ProgressBar(refinement_iterations)
        for i in range(refinement_iterations):
            comfy.model_management.throw_exception_if_processing_interrupted()
            best_idx = np.argmax(scores_np)
            masks_np, scores_np, low_res_masks = model.predict_inst(
                state,
                point_coords=point_coords,
                point_labels=point_labels,
                box=box_array,
                mask_input=low_res_masks[best_idx:best_idx+1],
                multimask_output=use_multimask,
                normalize_coords=True,
            )
            log.info(f"Refinement {i+1}/{refinement_iterations}, best score: {scores_np.max():.4f}")
            pbar.update(1)

        log.info(f"Prediction returned {masks_np.shape[0]} masks")
        log.info(f"  Mask shape: {masks_np.shape}")
        log.info(f"  Low-res shape: {low_res_masks.shape}")
        log.info(f"  Scores: {scores_np.tolist()}")

        if output_best_mask:
            # Select best mask (highest IoU score)
            best_idx = np.argmax(scores_np)
            best_mask = masks_np[best_idx]
            best_score = scores_np[best_idx]
            best_low_res = low_res_masks[best_idx]

            log.info(f"Selected mask {best_idx} with score {best_score:.4f}")

            # Convert to torch tensors
            masks = torch.from_numpy(best_mask).unsqueeze(0).float()  # [1, H, W]
            scores = torch.tensor([best_score])
            low_res_tensor = torch.from_numpy(best_low_res).unsqueeze(0).float()  # [1, H, W]
        else:
            # Output all mask candidates
            log.info(f"Outputting all {masks_np.shape[0]} mask candidates")
            masks = torch.from_numpy(masks_np).float()  # [N, H, W]
            scores = torch.from_numpy(scores_np).float()
            low_res_tensor = torch.from_numpy(low_res_masks).float()  # [N, H, W]

        # Compute bounding boxes from masks
        boxes_list = []
        for i in range(masks.shape[0]):
            mask_coords = torch.where(masks[i] > 0)
            if len(mask_coords[0]) > 0:
                y1 = mask_coords[0].min().item()
                y2 = mask_coords[0].max().item()
                x1 = mask_coords[1].min().item()
                x2 = mask_coords[1].max().item()
                boxes_list.append([x1, y1, x2, y2])
            else:
                boxes_list.append([0, 0, 0, 0])
        boxes = torch.tensor(boxes_list).float()

        # Convert to ComfyUI format
        comfy_masks = masks_to_comfy_mask(masks)

        # Create visualization
        vis_image = visualize_masks_on_image(
            pil_image, masks, boxes, scores, alpha=0.5
        )
        vis_tensor = pil_to_comfy_image(vis_image)

        # Format outputs
        boxes_list = tensor_to_list(boxes)
        scores_list = tensor_to_list(scores)
        boxes_json = json.dumps(boxes_list, indent=2)
        scores_json = json.dumps(scores_list, indent=2)

        log.info("Segmentation complete")

        # Cleanup
        del state
        gc.collect()
        comfy.model_management.soft_empty_cache()

        return io.NodeOutput(comfy_masks, low_res_tensor, vis_tensor, boxes_json, scores_json)


class SAM3MultipromptSegmentation(io.ComfyNode):
    """
    Multi-region segmentation using SAM3.

    Use this node to segment multiple separate objects/regions in one pass.
    Connect from SAM3MultiRegionCollector which provides multiple prompt regions.

    Each prompt region (with its own points and boxes) produces a separate mask.
    Output masks are batched - one mask per prompt region.

    Requires model loaded with enable_inst_interactivity=True.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SAM3MultipromptSegmentation",
            display_name="SAM3 Multiprompt Segmentation",
            category="SAM3",
            inputs=[
                io.Custom("SAM3_MODEL_CONFIG").Input("sam3_model_config",
                                              tooltip="SAM3 model config from LoadSAM3Model node"),
                io.Image.Input("image",
                               tooltip="Input image to perform segmentation on"),
                io.Custom("SAM3_MULTI_PROMPTS").Input("multi_prompts",
                                                      tooltip="Multi-region prompts from SAM3MultiRegionCollector. Each prompt region produces a separate mask."),
                io.Int.Input("refinement_iterations", default=0, min=0, max=10, optional=True,
                             tooltip="Number of refinement passes per region. Each pass feeds the mask back for cleaner edges."),
                io.Boolean.Input("use_multimask", default=False, optional=True,
                                 tooltip="If True, generates 3 mask candidates at different granularities for each prompt. If False, generates single mask directly."),
            ],
            outputs=[
                io.Mask.Output(display_name="masks"),
                io.Image.Output(display_name="visualization"),
            ],
        )

    @classmethod
    def execute(cls, sam3_model_config, image, multi_prompts, refinement_iterations=0,
                use_multimask=False):
        """
        Perform multi-region segmentation.
        """
        import json
        from ._model_cache import get_or_build_model
        import comfy.model_management

        sam3_model = get_or_build_model(sam3_model_config)

        comfy.model_management.load_models_gpu([sam3_model])

        processor = sam3_model.processor
        model = processor.model

        if hasattr(processor, 'sync_device_with_model'):
            processor.sync_device_with_model()

        # Check if interactive predictor is available
        if model.inst_interactive_predictor is None:
            log.error("inst_interactive_predictor not available")
            log.error("Make sure LoadSAM3Model was loaded with enable_inst_interactivity=True")
            pil_image = comfy_image_to_pil(image)
            img_w, img_h = pil_image.size
            empty_mask = torch.zeros(1, img_h, img_w)
            return io.NodeOutput(empty_mask, pil_to_comfy_image(pil_image))

        # Convert ComfyUI image to PIL
        pil_image = comfy_image_to_pil(image)
        img_w, img_h = pil_image.size
        log.info(f"Image size: {pil_image.size}")
        log.info(f"Processing {len(multi_prompts)} prompt regions")

        if len(multi_prompts) == 0:
            log.info("No prompts provided")
            empty_mask = torch.zeros(1, img_h, img_w)
            return io.NodeOutput(empty_mask, pil_to_comfy_image(pil_image))

        # Flush pending async CUDA ops and reclaim memory pool before the
        # heavy backbone forward pass.  Without this, cudaMallocAsync can
        # non-deterministically fail with "CUDA error: invalid argument"
        # on large images in NO_VRAM / lowvram mode.
        gc.collect()
        comfy.model_management.soft_empty_cache(force=True)

        # Set image once (feature extraction)
        state = processor.set_image(pil_image)

        all_masks = []
        all_scores = []

        # Process each prompt region
        pbar = comfy.utils.ProgressBar(len(multi_prompts))
        for prompt_idx, prompt in enumerate(multi_prompts):
            comfy.model_management.throw_exception_if_processing_interrupted()
            log.info(f"Processing prompt region {prompt_idx + 1}/{len(multi_prompts)}")

            # Collect points for this prompt
            all_points = []
            all_point_labels = []

            # Positive points
            pos_points = prompt.get("positive_points", {}).get("points", [])
            for pt in pos_points:
                px = pt[0] * img_w
                py = pt[1] * img_h
                all_points.append([px, py])
                all_point_labels.append(1)

            # Negative points
            neg_points = prompt.get("negative_points", {}).get("points", [])
            for pt in neg_points:
                px = pt[0] * img_w
                py = pt[1] * img_h
                all_points.append([px, py])
                all_point_labels.append(0)

            # Collect boxes for this prompt (use first box if any)
            box_array = None
            pos_boxes = prompt.get("positive_boxes", {}).get("boxes", [])
            if len(pos_boxes) > 0:
                b = pos_boxes[0]  # Use first positive box
                cx, cy, w, h = b
                x1 = (cx - w/2) * img_w
                y1 = (cy - h/2) * img_h
                x2 = (cx + w/2) * img_w
                y2 = (cy + h/2) * img_h
                box_array = np.array([x1, y1, x2, y2])

            point_coords = np.array(all_points) if all_points else None
            point_labels = np.array(all_point_labels) if all_point_labels else None

            log.info(f"  Points: {len(all_points)}, Box: {'Yes' if box_array is not None else 'No'}")

            if point_coords is None and box_array is None:
                log.info(f"  Skipping empty prompt region {prompt_idx}")
                continue

            # Run prediction for this prompt
            masks_np, scores_np, low_res_masks = model.predict_inst(
                state,
                point_coords=point_coords,
                point_labels=point_labels,
                box=box_array,
                mask_input=None,
                multimask_output=use_multimask,
                normalize_coords=True,
            )

            # Refinement iterations
            for i in range(refinement_iterations):
                comfy.model_management.throw_exception_if_processing_interrupted()
                best_idx = np.argmax(scores_np)
                masks_np, scores_np, low_res_masks = model.predict_inst(
                    state,
                    point_coords=point_coords,
                    point_labels=point_labels,
                    box=box_array,
                    mask_input=low_res_masks[best_idx:best_idx+1],
                    multimask_output=use_multimask,
                    normalize_coords=True,
                )

            # Select best mask for this prompt
            best_idx = np.argmax(scores_np)
            best_mask = masks_np[best_idx]
            best_score = scores_np[best_idx]

            all_masks.append(torch.from_numpy(best_mask).float())
            all_scores.append(best_score)
            log.info(f"  Mask score: {best_score:.4f}")
            pbar.update(1)

        if len(all_masks) == 0:
            log.info("No valid masks generated")
            empty_mask = torch.zeros(1, img_h, img_w)
            return io.NodeOutput(empty_mask, pil_to_comfy_image(pil_image))

        # Stack all masks into batch
        masks = torch.stack(all_masks, dim=0)  # [N, H, W]
        scores = torch.tensor(all_scores)

        log.info(f"Generated {masks.shape[0]} masks")

        # Compute bounding boxes for visualization
        boxes_list = []
        for i in range(masks.shape[0]):
            mask_coords = torch.where(masks[i] > 0)
            if len(mask_coords[0]) > 0:
                y1 = mask_coords[0].min().item()
                y2 = mask_coords[0].max().item()
                x1 = mask_coords[1].min().item()
                x2 = mask_coords[1].max().item()
                boxes_list.append([x1, y1, x2, y2])
            else:
                boxes_list.append([0, 0, 0, 0])
        boxes = torch.tensor(boxes_list).float()

        # Convert to ComfyUI format
        comfy_masks = masks_to_comfy_mask(masks)

        # Create visualization with all masks
        vis_image = visualize_masks_on_image(
            pil_image, masks, boxes, scores, alpha=0.5
        )
        vis_tensor = pil_to_comfy_image(vis_image)

        # Cleanup
        del state
        gc.collect()
        comfy.model_management.soft_empty_cache()

        return io.NodeOutput(comfy_masks, vis_tensor)


# Register the nodes
NODE_CLASS_MAPPINGS = {
    "SAM3Grounding": SAM3Grounding,
    "SAM3Segmentation": SAM3Segmentation,
    "SAM3MultipromptSegmentation": SAM3MultipromptSegmentation,
    "SAM3CreateBox": SAM3CreateBox,
    "SAM3CreatePoint": SAM3CreatePoint,
    "SAM3CombineBoxes": SAM3CombineBoxes,
    "SAM3CombinePoints": SAM3CombinePoints,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SAM3Grounding": "Speech Bubble Detector",
    "SAM3Segmentation": "SAM3 Point Segmentation",
    "SAM3MultipromptSegmentation": "SAM3 Multiprompt Segmentation",
    "SAM3CreateBox": "SAM3 Create Box",
    "SAM3CreatePoint": "SAM3 Create Point",
    "SAM3CombineBoxes": "SAM3 Combine Boxes",
    "SAM3CombinePoints": "SAM3 Combine Points",
}
