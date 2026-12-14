#!/usr/bin/env python3
"""Export SAM2.1 Hiera base+ image encoder and mask decoder to ONNX (static shapes).

Encoder: image (1,3,1024,1024) -> image_embed (1,256,64,64), feat_s0 (1,32,256,256), feat_s1 (1,64,128,128)
Decoder: image_embed, feat_s0, feat_s1, point_coords (1,MAX_PROMPT_POINTS,2),
         point_onehot (1,MAX_PROMPT_POINTS,5) -> masks (1,3,256,256), iou (1,3)

The decoder accepts up to MAX_PROMPT_POINTS prompts on the 1024x1024 canvas.
point_onehot is one-hot per prompt: 0=negative point, 1=positive point,
2/3=box corner 1/2, 4=padding. point_coords are already scaled to the canvas
(x*1024/W, y*1024/H); the wrapper adds SAM2's +0.5 pixel-center shift.

SAM2ImagePredictor embeds k real prompts followed by exactly one padding token.
The static N-slot interface always presents all N slots, so unused class-4 slots
must be attention-masked (large-negative additive bias on their keys) and only the
appended pad token stays visible; otherwise the decoder attends over extra
not-a-point tokens and its output no longer matches the official predictor.

--box is original-image pixel XYXY; it is converted to SAM2 prompt coordinates
by scaling x by 1024/W and y by 1024/H (no letterbox).
A PyTorch <-> ONNXRuntime parity check against SAM2ImagePredictor runs before
exiting: one box-prompt case and one point-prompt case.
"""

import argparse
import math
import os
import types

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

from sam2.build_sam import build_sam2

CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
IMAGE_SIZE = 1024
MAX_PROMPT_POINTS = 10
# Additive attention-logit bias for hidden padding slots. exp(-1e4) underflows to
# exactly 0 in fp32/fp16, so masked slots get zero softmax weight.
PAD_ATTN_BIAS = -1.0e4


def manual_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    scale_factor = 1.0 / math.sqrt(query.size(-1)) if scale is None else scale
    attn = torch.matmul(query, key.transpose(-2, -1)) * scale_factor
    if attn_mask is not None:
        attn = attn + attn_mask
    return torch.matmul(torch.softmax(attn, dim=-1), value)


class EncoderExport(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        backbone_out = self.model.forward_image(image)
        _, vision_feats, _, feat_sizes = self.model._prepare_backbone_features(backbone_out)
        if self.model.directly_add_no_mem_embed:
            vision_feats[-1] = vision_feats[-1] + self.model.no_mem_embed
        feats = [
            feat.permute(1, 2, 0).view(1, -1, *feat_size)
            for feat, feat_size in zip(vision_feats[::-1], feat_sizes[::-1])
        ][::-1]
        return feats[-1], feats[0], feats[1]


def install_masked_transformer(transformer):
    """Let the mask decoder's token-key attention ignore padding prompt slots.

    The stock decoder has no token mask and attends over every sparse prompt
    embedding. A fixed N-slot interface would feed N-k extra not-a-point tokens,
    which changes the output relative to SAM2ImagePredictor (k tokens + 1 pad).
    Adding a huge negative bias to the hidden slots' keys gives them exactly zero
    softmax weight, so the effective token set matches the official k+1 tokens.
    The bias is read from the ``_token_bias`` attribute set by DecoderExport.
    """

    def attention_forward(self, q, k, v, attn_bias=None):
        q = self.q_proj(q)
        k = self.k_proj(k)
        v = self.v_proj(v)
        q = self._separate_heads(q, self.num_heads)
        k = self._separate_heads(k, self.num_heads)
        v = self._separate_heads(v, self.num_heads)
        out = manual_sdpa(q, k, v, attn_mask=attn_bias)
        out = self._recombine_heads(out)
        return self.out_proj(out)

    def block_forward(self, queries, keys, query_pe, key_pe, token_bias=None):
        # Self attention over tokens; token_bias hides padding slots as keys.
        if self.skip_first_layer_pe:
            queries = self.self_attn(q=queries, k=queries, v=queries, attn_bias=token_bias)
        else:
            q = queries + query_pe
            attn_out = self.self_attn(q=q, k=q, v=queries, attn_bias=token_bias)
            queries = queries + attn_out
        queries = self.norm1(queries)

        # Cross attention, tokens attending to image embedding (image keys unmasked).
        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_token_to_image(q=q, k=k, v=keys)
        queries = queries + attn_out
        queries = self.norm2(queries)

        # MLP block.
        mlp_out = self.mlp(queries)
        queries = queries + mlp_out
        queries = self.norm3(queries)

        # Cross attention, image embedding attending to token keys (masked).
        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_image_to_token(q=k, k=q, v=queries, attn_bias=token_bias)
        keys = keys + attn_out
        keys = self.norm4(keys)

        return queries, keys

    def transformer_forward(self, image_embedding, image_pe, point_embedding):
        token_bias = getattr(self, "_token_bias", None)
        bs, c, h, w = image_embedding.shape
        image_embedding = image_embedding.flatten(2).permute(0, 2, 1)
        image_pe = image_pe.flatten(2).permute(0, 2, 1)

        queries = point_embedding
        keys = image_embedding
        for layer in self.layers:
            queries, keys = layer(queries, keys, point_embedding, image_pe, token_bias)

        # Final attention from tokens to image (image keys unmasked).
        q = queries + point_embedding
        k = keys + image_pe
        attn_out = self.final_attn_token_to_image(q=q, k=k, v=keys)
        queries = queries + attn_out
        queries = self.norm_final_attn(queries)

        return queries, keys

    # Instance-level patches keep the shared parameters in place; with no
    # `_token_bias` set the math is identical to stock SAM2.
    transformer.forward = types.MethodType(transformer_forward, transformer)
    for layer in transformer.layers:
        layer.forward = types.MethodType(block_forward, layer)
        for name in ("self_attn", "cross_attn_token_to_image", "cross_attn_image_to_token"):
            attn = getattr(layer, name)
            attn.forward = types.MethodType(attention_forward, attn)


class DecoderExport(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        dec = model.sam_mask_decoder
        # Mask decoder prepends these token embeddings before the sparse prompts.
        self.num_output_tokens = (1 if dec.pred_obj_scores else 0) + 1 + dec.num_mask_tokens
        pe = model.sam_prompt_encoder
        # 5x256 rows: point_embeddings[0..3] (negative/positive/box corners) + not_a_point.
        self.register_buffer("label_table", torch.cat([
            pe.point_embeddings[0].weight,
            pe.point_embeddings[1].weight,
            pe.point_embeddings[2].weight,
            pe.point_embeddings[3].weight,
            pe.not_a_point_embed.weight,
        ], dim=0).detach().clone())
        self.register_buffer("pad_token", pe.not_a_point_embed.weight.detach().clone().reshape(1, 1, -1))
        self.register_buffer("no_mask_embed", pe.no_mask_embed.weight.detach().clone().reshape(1, -1, 1, 1))

    def forward(self, image_embed, feat_s0, feat_s1, point_coords, point_onehot):
        pe = self.model.sam_prompt_encoder
        dec = self.model.sam_mask_decoder

        points = point_coords + 0.5
        point_pe = pe.pe_layer.forward_with_coords(points, pe.input_image_size)
        pad = point_onehot[..., 4:5]
        # Padding rows (class 4) replace their positional encoding with not_a_point;
        # real rows add their label embedding. Float arithmetic only: no integers.
        emb = point_pe * (1.0 - pad) + torch.matmul(point_onehot, self.label_table)
        emb = torch.cat([emb, self.pad_token.expand(1, 1, -1)], dim=1)

        # The official encoder appends exactly one padding token after k real
        # prompts. Keep the appended token visible but hide the unused class-4
        # slots, so the attention-visible sequence matches the official k+1 tokens.
        sparse_bias = torch.cat([pad, torch.zeros_like(pad[:, :1])], dim=1)  # (1, N+1, 1)
        token_bias = torch.cat(
            [
                torch.zeros(1, self.num_output_tokens, 1, dtype=pad.dtype, device=pad.device),
                PAD_ATTN_BIAS * sparse_bias,
            ],
            dim=1,
        ).reshape(1, 1, 1, self.num_output_tokens + MAX_PROMPT_POINTS + 1)

        dense = self.no_mask_embed.expand(1, -1, pe.image_embedding_size[0], pe.image_embedding_size[1])
        transformer = dec.transformer
        transformer._token_bias = token_bias
        try:
            low_res_masks, iou_pred, _, _ = dec(
                image_embeddings=image_embed,
                image_pe=pe.get_dense_pe(),
                sparse_prompt_embeddings=emb,
                dense_prompt_embeddings=dense,
                multimask_output=True,
                repeat_image=False,
                high_res_features=[feat_s0, feat_s1],
            )
        finally:
            transformer._token_bias = None
        return low_res_masks, iou_pred


def export_module(module, args, path, input_names, output_names, constant_folding=True):
    torch.cuda.empty_cache()
    # no_grad avoids retaining the large activation graph during tracing (export OOM).
    with torch.no_grad():
        torch.onnx.export(
            module,
            args,
            path,
            opset_version=17,
            input_names=input_names,
            output_names=output_names,
            do_constant_folding=constant_folding,
            training=torch.onnx.TrainingMode.EVAL,
            dynamo=False,
        )
    onnx.checker.check_model(path)
    print(f"exported {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def set_static_io_shapes(path, io_shapes):
    # torch 2.11's tracer feeds Python ints coming from Tensor.shape back into
    # view() as tensors, so the ONNX shape subgraph stays symbolic even though
    # the graph is fully static. Pin the concrete dims observed at runtime.
    model = onnx.load(path)
    for vi in list(model.graph.input) + list(model.graph.output):
        if vi.name in io_shapes:
            values = io_shapes[vi.name]
            dims = vi.type.tensor_type.shape.dim
            if len(dims) != len(values):
                raise SystemExit(
                    f"{vi.name}: ONNX rank {len(dims)} != static shape rank {len(values)}"
                )
            for i, value in enumerate(values):
                dims[i].ClearField("dim_param")
                dims[i].dim_value = int(value)
    onnx.checker.check_model(model)
    # Write a sibling temp file and atomically replace, so a crash mid-save
    # cannot leave a truncated artifact behind.
    tmp_path = path + ".tmp"
    onnx.save(model, tmp_path)
    os.replace(tmp_path, path)
    print(f"pinned static shapes in {path}: {io_shapes}")


def postprocess(low_res_masks, iou_pred, orig_hw):
    full = F.interpolate(low_res_masks.float(), orig_hw, mode="bilinear", align_corners=False)
    best = int(iou_pred[0].argmax().item())
    return (full[0, best] > 0.0).cpu().numpy(), best


def mask_iou(a, b):
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(a, b).sum() / union)


def parse_box(text):
    parts = text.split(",")
    if len(parts) != 4:
        raise SystemExit(f"--box must be x1,y1,x2,y2 (4 values), got {len(parts)}: {text!r}")
    try:
        x1, y1, x2, y2 = (float(p) for p in parts)
    except ValueError:
        raise SystemExit(f"--box values must be numbers: {text!r}") from None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise SystemExit(f"--box values must be finite: {text!r}")
    if not (x1 < x2 and y1 < y2):
        raise SystemExit(f"--box requires x1<x2 and y1<y2: {text!r}")
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="/home/pswaction/Action/CameraCode/sam2/checkpoints/sam2.1_hiera_base_plus.pt")
    parser.add_argument("--out_dir", default="deploy/onnx/artifacts")
    parser.add_argument("--sample_image", default="demo_data/kinect_driller_seq/rgb/0000001.png")
    parser.add_argument("--box", default="200,100,440,400", help="x1,y1,x2,y2 in original pixels")
    args = parser.parse_args()

    # Validate all inputs up front, before the expensive model build and export.
    if not os.path.isfile(args.ckpt):
        raise SystemExit(f"--ckpt not found: {args.ckpt}")
    if not os.path.isfile(args.sample_image) or not os.access(args.sample_image, os.R_OK):
        raise SystemExit(f"--sample_image missing or unreadable: {args.sample_image}")
    box = parse_box(args.box)

    os.makedirs(args.out_dir, exist_ok=True)

    model = build_sam2(CONFIG, args.ckpt, device="cuda", mode="eval")
    model.eval()
    install_masked_transformer(model.sam_mask_decoder.transformer)

    encoder = EncoderExport(model).eval()
    decoder = DecoderExport(model).eval()

    dummy_image = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device="cuda")
    with torch.no_grad():
        embed, s0, s1 = encoder(dummy_image)

    enc_path = os.path.join(args.out_dir, "sam2_encoder.onnx")
    dec_path = os.path.join(args.out_dir, "sam2_decoder.onnx")

    # Dummy prompt: a full-canvas box as two corner prompts, remaining slots padding.
    dummy_coords = torch.zeros(1, MAX_PROMPT_POINTS, 2, device="cuda")
    dummy_coords[0, 0] = torch.tensor([0.0, 0.0], device="cuda")
    dummy_coords[0, 1] = torch.tensor([float(IMAGE_SIZE), float(IMAGE_SIZE)], device="cuda")
    dummy_onehot = torch.zeros(1, MAX_PROMPT_POINTS, 5, device="cuda")
    dummy_onehot[0, 0, 2] = 1.0
    dummy_onehot[0, 1, 3] = 1.0
    dummy_onehot[0, 2:, 4] = 1.0

    with torch.no_grad():
        dummy_low, dummy_iou = decoder(embed, s0, s1, dummy_coords, dummy_onehot)

    # torch 2.11's legacy ONNX exporter mishandles scaled_dot_product_attention,
    # so trace a manual matmul/softmax equivalent instead. Both patches below are
    # global monkeypatches: restore them right after the exports and before the
    # parity section, so the eager reference runs stock SAM2 behavior.
    _orig_sdpa = torch.nn.functional.scaled_dot_product_attention
    _orig_repeat_interleave = torch.repeat_interleave

    def repeat_interleave_static(input, repeats, dim=None, *, output_size=None):
        # The tracer turns Tensor.shape[i] into a 0-dim tensor (static batch),
        # which selects repeat_interleave's tensor-repeats overload; fold it.
        if torch.is_tensor(repeats):
            repeats = int(repeats.item())
        return _orig_repeat_interleave(input, repeats, dim=dim, output_size=output_size)

    torch.nn.functional.scaled_dot_product_attention = manual_sdpa
    torch.repeat_interleave = repeat_interleave_static
    try:
        export_module(
            encoder,
            (dummy_image,),
            enc_path,
            ["image"],
            ["image_embed", "feat_s0", "feat_s1"],
        )
        export_module(
            decoder,
            (embed, s0, s1, dummy_coords, dummy_onehot),
            dec_path,
            ["image_embed", "feat_s0", "feat_s1", "point_coords", "point_onehot"],
            ["masks", "iou"],
            # Constant folding crashes the legacy exporter on mixed CUDA/CPU constants.
            constant_folding=False,
        )
    finally:
        torch.nn.functional.scaled_dot_product_attention = _orig_sdpa
        torch.repeat_interleave = _orig_repeat_interleave

    set_static_io_shapes(
        enc_path,
        {
            "image": tuple(dummy_image.shape),
            "image_embed": tuple(embed.shape),
            "feat_s0": tuple(s0.shape),
            "feat_s1": tuple(s1.shape),
        },
    )
    set_static_io_shapes(
        dec_path,
        {
            "image_embed": tuple(embed.shape),
            "feat_s0": tuple(s0.shape),
            "feat_s1": tuple(s1.shape),
            "point_coords": tuple(dummy_coords.shape),
            "point_onehot": tuple(dummy_onehot.shape),
            "masks": tuple(dummy_low.shape),
            "iou": tuple(dummy_iou.shape),
        },
    )

    # ---------------- parity: PyTorch wrapper vs ORT vs official predictor ----------------
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from sam2.utils.transforms import SAM2Transforms

    image_bgr = cv2.imread(args.sample_image)
    if image_bgr is None:
        raise SystemExit(f"cannot read sample image: {args.sample_image}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    orig_hw = image_rgb.shape[:2]

    transforms = SAM2Transforms(resolution=IMAGE_SIZE, mask_threshold=0.0)
    input_tensor = transforms(image_rgb)[None].to("cuda")
    with torch.no_grad():
        embed, s0, s1 = encoder(input_tensor)

    predictor = SAM2ImagePredictor(model)
    predictor.set_image(image_rgb)

    sess_e = ort.InferenceSession(enc_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    sess_d = ort.InferenceSession(dec_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print(f"ORT encoder providers: {sess_e.get_providers()}")
    print(f"ORT decoder providers: {sess_d.get_providers()}")
    ort_embed, ort_s0, ort_s1 = sess_e.run(None, {"image": input_tensor.cpu().numpy()})

    def build_prompt(point_coords_scaled, classes):
        coords = torch.zeros(1, MAX_PROMPT_POINTS, 2, dtype=torch.float, device="cuda")
        coords[0, : len(classes)] = torch.as_tensor(
            point_coords_scaled, dtype=torch.float, device="cuda"
        ).reshape(-1, 2)
        onehot = torch.zeros(1, MAX_PROMPT_POINTS, 5, dtype=torch.float, device="cuda")
        onehot[0, torch.arange(len(classes), device="cuda"), torch.as_tensor(classes, device="cuda")] = 1.0
        onehot[0, len(classes):, 4] = 1.0
        return coords, onehot

    def run_case(name, coords, onehot, ref_masks, ref_ious):
        ref_ious = np.asarray(ref_ious, dtype=np.float32)
        ref_best = int(np.argmax(ref_ious))
        ref_mask = ref_masks[ref_best]

        with torch.no_grad():
            low, iou = decoder(embed, s0, s1, coords, onehot)
        torch_ious = iou[0].detach().cpu().numpy()
        torch_mask, torch_best = postprocess(low.cpu(), iou.cpu(), orig_hw)

        ort_masks, ort_iou = sess_d.run(
            None,
            {
                "image_embed": ort_embed,
                "feat_s0": ort_s0,
                "feat_s1": ort_s1,
                "point_coords": coords.cpu().numpy(),
                "point_onehot": onehot.cpu().numpy(),
            },
        )
        ort_ious = np.asarray(ort_iou[0], dtype=np.float32)
        ort_mask, ort_best = postprocess(torch.from_numpy(ort_masks), torch.from_numpy(ort_iou), orig_hw)

        print(f"[{name}] torch ious={torch_ious} best={torch_best}")
        print(f"[{name}] ref   ious={ref_ious} best={ref_best}")
        print(f"[{name}] ort   ious={ort_ious} best={ort_best}")

        torch_px = int(np.count_nonzero(torch_mask))
        ref_px = int(np.count_nonzero(ref_mask))
        ort_px = int(np.count_nonzero(ort_mask))
        print(f"[{name}] mask pixels: torch={torch_px} ref={ref_px} ort={ort_px}")

        problems = []
        if torch_px == 0 or ref_px == 0 or ort_px == 0:
            problems.append(
                f"[{name}] empty mask (torch={torch_px} ref={ref_px} ort={ort_px}); "
                "IoU parity would be vacuous"
            )
        if torch_best != ref_best:
            problems.append(f"[{name}] best mask mismatch: torch={torch_best} ref={ref_best}")
        if ort_best != ref_best:
            problems.append(f"[{name}] best mask mismatch: ort={ort_best} ref={ref_best}")
        if not np.allclose(torch_ious, ref_ious, atol=1e-3, rtol=1e-3):
            problems.append(f"[{name}] iou score mismatch: torch={torch_ious} ref={ref_ious}")
        if not np.allclose(ort_ious, torch_ious, atol=5e-3, rtol=5e-3):
            problems.append(f"[{name}] iou score mismatch: ort={ort_ious} torch={torch_ious}")

        iou_torch_ref = mask_iou(torch_mask, ref_mask)
        iou_torch_ort = mask_iou(torch_mask, ort_mask)
        print(f"[{name}] iou torch-vs-ref = {iou_torch_ref:.4f}")
        print(f"[{name}] iou torch-vs-ort = {iou_torch_ort:.4f}")
        if iou_torch_ref < 0.99:
            problems.append(f"[{name}] mask IoU torch-vs-ref {iou_torch_ref:.4f} < 0.99")
        if iou_torch_ort < 0.99:
            problems.append(f"[{name}] mask IoU torch-vs-ort {iou_torch_ort:.4f} < 0.99")
        return problems

    failures = []

    # Case 1: box prompt as two corner points (labels 2 and 3).
    box_t = torch.as_tensor(box, dtype=torch.float, device="cuda")[None]
    # --box is original-image pixel XYXY; transform_boxes scales x by 1024/W and
    # y by 1024/H (no letterbox) into SAM2 prompt coordinates.
    box_scaled = transforms.transform_boxes(box_t, normalize=True, orig_hw=orig_hw)
    box_coords, box_onehot = build_prompt(box_scaled, [2, 3])
    ref_masks, ref_ious, _ = predictor.predict(box=box, multimask_output=True)
    failures += run_case("box", box_coords, box_onehot, ref_masks, ref_ious)

    # Case 2: positive click at the box center plus a negative click at (10, 10).
    cx = (float(box[0]) + float(box[2])) / 2.0
    cy = (float(box[1]) + float(box[3])) / 2.0
    point_coords_px = np.array([[cx, cy], [10.0, 10.0]], dtype=np.float32)
    point_labels = np.array([1, 0], dtype=np.int32)
    point_scaled = transforms.transform_coords(
        torch.as_tensor(point_coords_px, dtype=torch.float, device="cuda"),
        normalize=True,
        orig_hw=orig_hw,
    )
    pt_coords, pt_onehot = build_prompt(point_scaled, [1, 0])
    ref_masks, ref_ious, _ = predictor.predict(
        point_coords=point_coords_px, point_labels=point_labels, multimask_output=True
    )
    failures += run_case("points", pt_coords, pt_onehot, ref_masks, ref_ious)

    if failures:
        raise SystemExit("SAM2 export parity failed:\n  " + "\n  ".join(failures))
    print("SAM2 export parity PASSED")


if __name__ == "__main__":
    main()
