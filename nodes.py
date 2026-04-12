"""
ComfyUI custom nodes for FASHN Human Parser (SegFormer-B4).
Model: https://github.com/fashn-AI/fashn-human-parser
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# ---------------------------------------------------------------------------
# Label definitions (mirrors fashn_human_parser.labels)
# ---------------------------------------------------------------------------
IDS_TO_LABELS = {
    0: "background",
    1: "face",
    2: "hair",
    3: "top",
    4: "dress",
    5: "skirt",
    6: "pants",
    7: "belt",
    8: "bag",
    9: "hat",
    10: "scarf",
    11: "glasses",
    12: "arms",
    13: "hands",
    14: "legs",
    15: "feet",
    16: "torso",
    17: "jewelry",
}

LABELS_TO_IDS = {v: k for k, v in IDS_TO_LABELS.items()}

ALL_LABEL_NAMES = [IDS_TO_LABELS[i] for i in sorted(IDS_TO_LABELS)]

# Distinct colors (RGB) for visualisation – one per class
LABEL_COLORS = [
    (0,   0,   0),    # 0  background  – black
    (255, 218, 185),  # 1  face        – peach
    (139,  69,  19),  # 2  hair        – brown
    (255, 165,   0),  # 3  top         – orange
    (255,  20, 147),  # 4  dress       – deep pink
    (148,   0, 211),  # 5  skirt       – purple
    (0,   128, 128),  # 6  pants       – teal
    (101,  67,  33),  # 7  belt        – dark brown
    (255, 215,   0),  # 8  bag         – gold
    (0,   191, 255),  # 9  hat         – deep sky blue
    (144, 238, 144),  # 10 scarf       – light green
    (192, 192, 192),  # 11 glasses     – silver
    (255, 127,  80),  # 12 arms        – coral
    (255,  99,  71),  # 13 hands       – tomato
    (135, 206, 235),  # 14 legs        – sky blue
    (210, 180, 140),  # 15 feet        – tan
    (50,  205,  50),  # 16 torso       – lime green
    (220, 20,   60),  # 17 jewelry     – crimson
]

INPUT_HEIGHT = 576
INPUT_WIDTH  = 384
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MODEL_ID = "fashn-ai/fashn-human-parser"


# ---------------------------------------------------------------------------
# Lazy model cache
# ---------------------------------------------------------------------------
_parser_cache: dict = {}   # key: (model_id, dtype_str)  value: model


def _get_model(model_id: str, dtype: torch.dtype, device: torch.device):
    key = (model_id, str(dtype), str(device))
    if key not in _parser_cache:
        from transformers import SegformerForSemanticSegmentation
        print(f"[FashnHumanParser] Loading model {model_id} …")
        model = SegformerForSemanticSegmentation.from_pretrained(model_id)
        model.to(device=device, dtype=dtype)
        model.eval()
        _parser_cache[key] = model
        print("[FashnHumanParser] Model loaded.")
    return _parser_cache[key]


# ---------------------------------------------------------------------------
# Helper: ComfyUI IMAGE tensor (B,H,W,C float32 0-1)  <->  numpy uint8 RGB
# ---------------------------------------------------------------------------
def comfy_image_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """(B,H,W,C) float32 0-1  ->  (H,W,3) uint8 RGB  (first frame only)."""
    arr = tensor[0].cpu().numpy()           # H,W,C  float32
    arr = (arr * 255).clip(0, 255).astype(np.uint8)
    return arr


def numpy_to_comfy_image(arr: np.ndarray) -> torch.Tensor:
    """(H,W,3) uint8 RGB  ->  (1,H,W,C) float32 0-1."""
    t = torch.from_numpy(arr.astype(np.float32) / 255.0)
    return t.unsqueeze(0)                   # 1,H,W,C


def mask_to_comfy_mask(mask_np: np.ndarray) -> torch.Tensor:
    """(H,W) float32 0-1  ->  (1,H,W) ComfyUI MASK."""
    t = torch.from_numpy(mask_np.astype(np.float32))
    return t.unsqueeze(0)


# ---------------------------------------------------------------------------
# Preprocessing (mirrors parser.py exactly)
# ---------------------------------------------------------------------------
def preprocess(image_np: np.ndarray) -> torch.Tensor:
    import cv2
    resized = cv2.resize(image_np, (INPUT_WIDTH, INPUT_HEIGHT),
                         interpolation=cv2.INTER_AREA)
    norm = resized.astype(np.float32) / 255.0
    norm = (norm - IMAGENET_MEAN) / IMAGENET_STD
    t = torch.from_numpy(norm.transpose(2, 0, 1))   # CHW
    return t


# ---------------------------------------------------------------------------
# Shared inference helper
# ---------------------------------------------------------------------------
@torch.inference_mode()
def _run_inference(image_np: np.ndarray, model_id: str,
                   device: torch.device, dtype: torch.dtype) -> np.ndarray:
    """Returns (H,W) int numpy array with class IDs 0-17."""
    model = _get_model(model_id, dtype, device)
    tensor = preprocess(image_np).unsqueeze(0).to(device=device, dtype=dtype)
    outputs = model(pixel_values=tensor)
    logits  = outputs.logits                          # 1,18,H',W'
    upsampled = F.interpolate(
        logits,
        size=(image_np.shape[0], image_np.shape[1]),
        mode="bilinear",
        align_corners=False,
    )
    seg = upsampled.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.int32)
    return seg


# ---------------------------------------------------------------------------
# Node 1 – FashnHumanParserNode
#   Outputs: segmentation mask image (coloured), raw label-ID mask (MASK),
#            optional per-class binary masks
# ---------------------------------------------------------------------------
class FashnHumanParserNode:
    """
    Run FASHN SegFormer-B4 human parser on an image.
    Produces a colour-coded segmentation image and a label-ID mask.
    """

    CATEGORY = "FASHN/Human Parser"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image":    ("IMAGE",),
                "device":   (["auto", "cuda", "cpu", "mps"],),
                "dtype":    (["float32", "float16", "bfloat16"],),
                "model_id": ("STRING", {"default": MODEL_ID}),
            },
        }

    RETURN_TYPES  = ("IMAGE", "MASK")
    RETURN_NAMES  = ("segmentation_image", "label_id_mask")
    FUNCTION      = "parse"

    def parse(self, image: torch.Tensor, device: str,
              dtype: str, model_id: str):

        # Resolve device
        if device == "auto":
            _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            _device = torch.device(device)

        _dtype = {"float32": torch.float32,
                  "float16": torch.float16,
                  "bfloat16": torch.bfloat16}[dtype]

        img_np = comfy_image_to_numpy(image)           # H,W,3 uint8
        seg    = _run_inference(img_np, model_id, _device, _dtype)  # H,W int

        # --- colour segmentation image ---
        H, W = seg.shape
        colour = np.zeros((H, W, 3), dtype=np.uint8)
        for class_id, rgb in enumerate(LABEL_COLORS):
            colour[seg == class_id] = rgb
        seg_image = numpy_to_comfy_image(colour)       # 1,H,W,3 float32

        # --- label-ID mask (normalised to 0-1 so values are 0/17) ---
        label_mask = (seg.astype(np.float32) / 17.0).clip(0, 1)
        comfy_mask = mask_to_comfy_mask(label_mask)    # 1,H,W

        return (seg_image, comfy_mask)


# ---------------------------------------------------------------------------
# Node 2 – FashnHumanParserMaskNode
#   Extracts a binary mask for one or more selected labels
# ---------------------------------------------------------------------------
class FashnHumanParserMaskNode:
    """
    Run FASHN SegFormer-B4 and return a binary MASK for the chosen body part(s).
    Multiple labels are OR-combined into a single mask.
    """

    CATEGORY = "FASHN/Human Parser"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image":    ("IMAGE",),
                "label":    (ALL_LABEL_NAMES, {"default": "top"}),
                "device":   (["auto", "cuda", "cpu", "mps"],),
                "dtype":    (["float32", "float16", "bfloat16"],),
                "model_id": ("STRING", {"default": MODEL_ID}),
            },
            "optional": {
                # Additional labels to merge (comma-separated, e.g. "dress,skirt")
                "extra_labels": ("STRING", {"default": ""}),
                # Soft-erode / soft-dilate the mask
                "blur_radius":  ("INT",    {"default": 0, "min": 0, "max": 64}),
                # Invert output mask
                "invert":       ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES  = ("MASK",)
    RETURN_NAMES  = ("mask",)
    FUNCTION      = "extract_mask"

    def extract_mask(self, image: torch.Tensor, label: str,
                     device: str, dtype: str, model_id: str,
                     extra_labels: str = "", blur_radius: int = 0,
                     invert: bool = False):
        if device == "auto":
            _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            _device = torch.device(device)

        _dtype = {"float32": torch.float32,
                  "float16": torch.float16,
                  "bfloat16": torch.bfloat16}[dtype]

        img_np = comfy_image_to_numpy(image)
        seg    = _run_inference(img_np, model_id, _device, _dtype)

        # Collect target class IDs
        target_ids = {LABELS_TO_IDS[label]}
        for extra in extra_labels.split(","):
            extra = extra.strip()
            if extra and extra in LABELS_TO_IDS:
                target_ids.add(LABELS_TO_IDS[extra])

        # Build binary float mask
        binary = np.zeros(seg.shape, dtype=np.float32)
        for cid in target_ids:
            binary[seg == cid] = 1.0

        if blur_radius > 0:
            import cv2
            ksize = blur_radius * 2 + 1
            binary = cv2.GaussianBlur(binary, (ksize, ksize), 0)

        if invert:
            binary = 1.0 - binary

        mask = mask_to_comfy_mask(binary)   # 1,H,W
        return (mask,)


# ---------------------------------------------------------------------------
# Node 3 – FashnHumanParserBatchMasksNode
#   Returns one MASK tensor (B,H,W) stacked – one per label class
# ---------------------------------------------------------------------------
class FashnHumanParserBatchMasksNode:
    """
    Run FASHN SegFormer-B4 and return ALL 18 class masks stacked as a
    single (18, H, W) MASK batch.  Useful for downstream compositing.
    """

    CATEGORY = "FASHN/Human Parser"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image":    ("IMAGE",),
                "device":   (["auto", "cuda", "cpu", "mps"],),
                "dtype":    (["float32", "float16", "bfloat16"],),
                "model_id": ("STRING", {"default": MODEL_ID}),
            },
        }

    RETURN_TYPES  = ("MASK",)
    RETURN_NAMES  = ("all_masks",)
    FUNCTION      = "get_all_masks"

    def get_all_masks(self, image: torch.Tensor, device: str,
                      dtype: str, model_id: str):
        if device == "auto":
            _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            _device = torch.device(device)

        _dtype = {"float32": torch.float32,
                  "float16": torch.float16,
                  "bfloat16": torch.bfloat16}[dtype]

        img_np = comfy_image_to_numpy(image)
        seg    = _run_inference(img_np, model_id, _device, _dtype)

        masks = []
        for class_id in range(18):
            m = (seg == class_id).astype(np.float32)
            masks.append(torch.from_numpy(m))

        stacked = torch.stack(masks, dim=0)   # 18,H,W
        return (stacked,)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
NODE_CLASS_MAPPINGS = {
    "FashnHumanParser":           FashnHumanParserNode,
    "FashnHumanParserMask":       FashnHumanParserMaskNode,
    "FashnHumanParserBatchMasks": FashnHumanParserBatchMasksNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FashnHumanParser":           "FASHN Human Parser",
    "FashnHumanParserMask":       "FASHN Human Parser (Mask)",
    "FashnHumanParserBatchMasks": "FASHN Human Parser (All Masks)",
}
