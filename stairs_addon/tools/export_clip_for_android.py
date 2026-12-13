"""
Run ONCE on your PC / Colab. Produces the two assets the Kotlin code needs:
  clip_image_encoder.onnx   (int8-quantized, ~90 MB instead of ~350 MB)
  clip_text_embeds.bin      (precomputed text embeddings, float32, N x 512)
  clip_scene_labels.txt     (same order as the embeddings)

pip install torch transformers onnx onnxruntime
"""
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor
from onnxruntime.quantization import quantize_dynamic, QuantType

MODEL_ID = "openai/clip-vit-base-patch32"
SCENES = [
    "a photo looking up a staircase",           # 0 up   (keep this order!)
    "a photo looking down a staircase",         # 1 down
    "a photo of a flat floor with tile pattern",
    "a photo of a plain wall",
    "a photo of a ramp",
    "a photo of a room",
    "a photo of a street or corridor",
]

model = CLIPModel.from_pretrained(MODEL_ID).eval()
proc = CLIPProcessor.from_pretrained(MODEL_ID)


class ImageEncoder(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, pixel_values):
        f = self.m.get_image_features(pixel_values=pixel_values)
        if hasattr(f, "pooler_output"):
            f = f.pooler_output
        return f / f.norm(dim=-1, keepdim=True)


torch.onnx.export(
    ImageEncoder(model),
    torch.randn(1, 3, 224, 224),
    "clip_image_encoder_fp32.onnx",
    input_names=["pixel_values"],
    output_names=["embedding"],
    opset_version=14,
    dynamic_axes=None,
    dynamo=False,
)
quantize_dynamic("clip_image_encoder_fp32.onnx", "clip_image_encoder.onnx",
                 weight_type=QuantType.QUInt8)

with torch.no_grad():
    t = proc(text=SCENES, return_tensors="pt", padding=True)
    te = model.get_text_features(**t)
    if hasattr(te, "pooler_output"):
        te = te.pooler_output
    te = te / te.norm(dim=-1, keepdim=True)
te.numpy().astype("<f4").tofile("clip_text_embeds.bin")
open("clip_scene_labels.txt", "w").write("\n".join(SCENES))
print("embedding dim:", te.shape[1], "| logit scale:", float(model.logit_scale.exp()))
print("Copy the 3 output files into app/src/main/assets/")
