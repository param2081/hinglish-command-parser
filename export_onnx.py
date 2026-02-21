import os
import time
import numpy as np
import torch
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType
import onnxruntime as ort

import config as cfg
from model import HinglishParser


def load_model():
    model = HinglishParser(
        vocab_sz=cfg.VOCAB_SZ, n_intents=len(cfg.INTENTS), n_slots=len(cfg.SLOT_TAGS),
        d_model=cfg.D_MODEL, n_heads=cfg.N_HEADS, n_layers=cfg.N_LAYERS,
        d_ff=cfg.D_FF, max_len=cfg.MAX_LEN, pad_idx=cfg.PAD_IDX, drop=0.0,
    )
    state = torch.load(os.path.join(cfg.CKPT_DIR, "best.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def export(model, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.join(out_dir, "hinglish_parser.onnx")
    quant_path = os.path.join(out_dir, "hinglish_parser_q8.onnx")

    dummy_ids = torch.randint(0, cfg.VOCAB_SZ, (1, cfg.MAX_LEN))
    dummy_mask = torch.ones(1, cfg.MAX_LEN, dtype=torch.long)

    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask),
        onnx_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["intent_logits", "slot_logits"],
        dynamic_axes={
            "input_ids": {0: "batch"},
            "attention_mask": {0: "batch"},
            "intent_logits": {0: "batch"},
            "slot_logits": {0: "batch"},
        },
        opset_version=14,
    )

    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print(f"exported: {onnx_path}")

    sz_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"  size: {sz_mb:.1f} MB")

    # uint8 quantization — tried int8 first but onnxruntime complained
    quantize_dynamic(onnx_path, quant_path, weight_type=QuantType.QUInt8)
    qsz_mb = os.path.getsize(quant_path) / (1024 * 1024)
    print(f"quantized: {quant_path}")
    print(f"  size: {qsz_mb:.1f} MB")

    return quant_path


def benchmark(onnx_path, n_runs=100):
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    ids = np.random.randint(0, cfg.VOCAB_SZ, (1, cfg.MAX_LEN)).astype(np.int64)
    mask = np.ones((1, cfg.MAX_LEN), dtype=np.int64)

    for _ in range(10):
        sess.run(None, {"input_ids": ids, "attention_mask": mask})

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(None, {"input_ids": ids, "attention_mask": mask})
        times.append((time.perf_counter() - t0) * 1000)

    times = np.array(times)
    print(f"\nlatency ({n_runs} runs):")
    print(f"  mean:   {times.mean():.2f} ms")
    print(f"  median: {np.median(times):.2f} ms")
    print(f"  p95:    {np.percentile(times, 95):.2f} ms")
    print(f"  p99:    {np.percentile(times, 99):.2f} ms")


if __name__ == "__main__":
    model = load_model()
    qpath = export(model, cfg.EXPORT_DIR)
    benchmark(qpath)
