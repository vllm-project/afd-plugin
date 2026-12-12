# SPDX-License-Identifier: Apache-2.0
# Copyright contributors to the AFD plugin project
"""Adapt the CANN 9.2 Ascend 950 MX entry points to select layer addresses."""
import hashlib
import re
import shutil
import sys
from pathlib import Path

# The A5 host tiling and entry adaptations were qualified against this 9.2
# source tree. Bind the ordered relative names as well as every header body.
# Include the transitive common headers found via KERNEL_COMPILE_OPTS.
PINNED_MX_TREES = (
    ("grouped_matmul/op_kernel", "475bcda8f7a67ed2372587b33bdf855d48fd3c8e70b23aec72f82d840ffe774c"),
    ("grouped_matmul_swiglu_quant_v2/op_kernel", "1cdaab311c1f333142b4dd5ed6791be25718c8952c671a18057d8ec9858fe740"),
    ("common", "e2d9eb73f894ba1c0a6eb41bbaab1a55f2f0ea87564e0a8953b4c2cb0cd32b19"),
)
SOURCE_SUFFIXES = (".c", ".cc", ".cpp", ".h", ".hpp", ".hh", ".inc", ".inl", ".tpp", ".cuh")


def verify_sources(sdk):
    for folder, expected in PINNED_MX_TREES:
        root = sdk / folder
        digest = hashlib.sha256()
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix in SOURCE_SUFFIXES:
                digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
                digest.update(hashlib.sha256(path.read_bytes()).digest())
        if digest.hexdigest() != expected:
            raise ValueError(
                f"Incompatible CANN MX source under {root}: got {digest.hexdigest()}, "
                f"expected {expected}. Use the qualified 9.2 operator sources."
            )


def revise(path, changes):
    text = path.read_text(encoding="utf-8-sig")
    for old, replacement in changes:
        text, count = re.subn(old, replacement, text)
        if count == 0:
            raise ValueError(f"{path}: CANN source does not match {old!r}")
    path.write_text(text, encoding="utf-8")


def choose_layer(tiling_type):
    return f"ReadMxLayer<{tiling_type}>(layerIndex, tiling)"


def adapt_w2(op, name):
    sliding = op / "arch35/quant_adaptive_sliding_window_templates"
    revise(sliding / "gqmm_tensor_api_mx_kernel.h", [
        (r"TPipe \*(\w+)\)", r"TPipe *\1, int64_t layer)"),
        (r"(GetTensorAddr<(?:BType|BiasType|AscendC::fp8_e8m0_t)>\()0(, (?:weight|bias|scale)\))",
         r"\g<1>layer\2"),
    ])
    revise(sliding / "gmm_weight_quant_tensor_api_mx_kernel.h", [
        (r"(\*mmTilingData)\)", r"\1, int64_t layer)"),
        (r"(GetTensorAddr<(?:WeightType|ScaleBType|BiasType)>\()0(, (?:weight|antiquantScale|bias)\))",
         r"\g<1>layer\2"),
    ])
    entry = op / f"{name}_apt.cpp"
    revise(entry, [
        (r'(#include "grouped_matmul_utils.h")', r'\1\n#include "layered/layered_mx_addr.h"'),
        (rf"void {name}\(", f"void {name}_layered_mx("),
        (r"GM_ADDR perTokenScale, GM_ADDR y,",
         "GM_ADDR perTokenScale, GM_ADDR layerIndex, GM_ADDR allWeight, GM_ADDR allWeightScale,\n"
         "                                          GM_ADDR allBias, GM_ADDR y,"),
        (r"(    GM_ADDR user1 = GetUserWorkspace\(workspace\);)",
         r"\1" + """
    // ### PATCH START: use the device-selected layer's TensorList.
    weight = allWeight;
    scale = allWeightScale;
    antiquantScale = allWeightScale;
    bias = allBias;
    // ### PATCH END: use the device-selected layer's TensorList."""),
        (r"(GmmTensorApiMxKernel<[^;]+?&gmmQuantParams_, &mmTilingData_, &tPipe)\);",
         r"\1, " + choose_layer("GMMQuantBasicApiTilingData") + ");"),
        (r"(&gmmBaseParams_, &mmTilingData_)\);",
         r"\1, " + choose_layer("GMMWeightQuantTilingData") + ");"),
    ])



def adapt_w13(op, common, name):
    arch = op / "arch35"
    revise(common / "cgmct/kernel/kernel_gmm_swiglu_mxquant.h", [
        (r"(uint8_t isMxWeightNzMultiTensor;)", r"\1\n        int64_t layer = 0;"),
        (r"isMxWeightNzMultiTensor \? groupIdx : 0",
         "isMxWeightNzMultiTensor ? groupIdx : params.gmmParams.layer"),
    ])
    for header in ("grouped_matmul_swiglu_quant_v2_mxquant.h",
                   "grouped_matmul_swiglu_quant_v2_mxfp4_weight_nz.h"):
        revise(arch / header, [
            (r"GMMSwigluQuantTilingDataParams", "GMMSwigluQuantV2TilingDataParams"),
            (r"(GM_ADDR workspace, GM_ADDR tiling)\)", r"\1, int64_t layer)"),
            (r"(    gmmParams.matmulTiling = &mmTilingData_;)", r"\1\n    gmmParams.layer = layer;"),
        ])
    revise(arch / "grouped_matmul_tensor_api_swiglu_quant_v2_mxfp8_kernel.h", [
        (r"(GM_ADDR workspace,\s*GM_ADDR tiling)\)", r"\1, int64_t layer)"),
        (r"(GetTensorAddr<(?:BType|AscendC::fp8_e8m0_t)>\()0(, weight(?:Scale)?\))",
         r"\g<1>layer\2"),
    ])
    revise(arch / "weight_quant_basic_block/gmmsq_weight_quant_resplit_controller.h", [
        (r"(\*__restrict baseTiling)\)", r"\1, int64_t layer)"),
        (r"(GetTensorAddr<(?:wType|weightScaleType)>\()0(, weight(?:Scale)?TensorPtr_\))",
         r"\g<1>layer\2"),
    ])
    entry = op / f"{name}_apt.cpp"
    revise(entry, [
        (r'(#include "kernel_tiling/kernel_tiling.h")',
         r'\1\n#include "layered/layered_mx_addr.h"\n'
         r'#include "arch35/grouped_matmul_swiglu_quant_v2_tiling_data.h"'),
        (r"#else\n    TPipe tPipe;", "#else\n    REGISTER_NONE_TILING;\n    TPipe tPipe;"),
        (rf"void {name}\(", f"void {name}_layered_mx("),
        (r"GM_ADDR bias, GM_ADDR smoothScale, GM_ADDR y,",
         "GM_ADDR bias, GM_ADDR smoothScale, GM_ADDR layerIndex,\n"
         "                                                          GM_ADDR allWeight, GM_ADDR allWeightScale, GM_ADDR y,"),
        (r"(GM_ADDR workspace, GM_ADDR tiling\)\n\{)",
         r"\1\n    weight = allWeight;\n    weightScale = allWeightScale;"),
        (r"(&tilingDataIn)\);", r"\1, " + choose_layer("GMMSQArch35Tiling::GMMSQWeightQuantTilingData") + ");"),
        (r"(GmmSwiglu(?:Aswt|MxFp4WeightNz)<[^;]+?workspace,\s*tiling)\);",
         r"\1, " + choose_layer("GMMSwigluQuantV2TilingDataParams") + ");"),
        (r"(GmmTensorApiSwigluQuantMxFp8Kernel<[^;]+?workspace,\s*tiling)\);",
         r"\1, " + choose_layer("GroupedMatmulSwigluQuantV2TensorApi::GMMSwigluQuantV2TensorApiTilingData") + ");"),
    ])



def main(sdk, dest, entry_dir=None):
    verify_sources(sdk)
    common = dest / "common"
    cgmct = common / "cgmct/kernel"
    cgmct.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(sdk / "common/cgmct/kernel/kernel_gmm_swiglu_mxquant.h",
                    cgmct / "kernel_gmm_swiglu_mxquant.h")
    for name, adapt in (("grouped_matmul", adapt_w2), ("grouped_matmul_swiglu_quant_v2", adapt_w13)):
        op = dest / name / "op_kernel"
        shutil.copytree(sdk / name / "op_kernel", op, dirs_exist_ok=True)
        op_type = "".join(part.capitalize() for part in name.split("_"))
        for key in op.rglob("*tiling_key.h"):
            payload = key.read_text(encoding="utf-8-sig")
            changed = re.sub(rf"(ASCENDC_TPL_ARGS_DECL\(\s*){op_type}\b",
                             rf"\g<1>{op_type}LayeredMx", payload)
            if changed != payload:
                key.write_text(changed, encoding="utf-8")
        if name == "grouped_matmul":
            adapt(op, name)
        else:
            if entry_dir is not None:
                for header in ("grouped_matmul_swiglu_quant_v2_tiling_data.h", "grouped_matmul_swiglu_quant_swiglu_params.h"):
                    shutil.copyfile(entry_dir / "arch35" / header, op / "arch35" / header)
            adapt(op, common, name)
        entry = op / f"{name}_apt.cpp"
        payload = entry.read_text(encoding="utf-8")
        payload = re.sub(r'#include "(arch35/|grouped_matmul_utils.h)',
                         rf'#include "afd_layered_mx/{name}/op_kernel/\g<1>', payload)
        if entry_dir is not None:
            (entry_dir / f"{name}_layered_mx.cpp").write_text(payload, encoding="utf-8")
        entry.replace(entry.with_suffix(".inc"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) == 4 else None)
