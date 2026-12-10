#!/usr/bin/env python3
"""Produce an INT8 (dynamically quantized) ArcFace model.

    python tools/quantize.py [--input models/w600k_r50.onnx]
                             [--output models/w600k_r50_int8.onnx]

Dynamic quantization stores Conv/Gemm weights as 8-bit integers and computes
activation scales at run time, so it needs no calibration data. Before
quantizing, ONNX Runtime's pre-processing pass folds BatchNormalization into
the neighbouring convolutions; otherwise those stay as float ops between
integer convolutions.

Requires: pip install onnx onnxruntime
"""
import argparse
import os
import tempfile

from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default="models/w600k_r50.onnx")
    parser.add_argument("--output", default="models/w600k_r50_int8.onnx")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        prepared = os.path.join(tmp, "prepared.onnx")
        quant_pre_process(args.input, prepared, skip_symbolic_shape=True)
        quantize_dynamic(
            prepared,
            args.output,
            # ConvInteger on the CPU provider requires unsigned 8-bit weights.
            weight_type=QuantType.QUInt8,
        )

    before = os.path.getsize(args.input)
    after = os.path.getsize(args.output)
    print(f"{args.input}: {before / 1e6:.1f} MB")
    print(f"{args.output}: {after / 1e6:.1f} MB ({before / after:.2f}x smaller)")


if __name__ == "__main__":
    main()
