# vLLM 0.33.0 patch for Nex-N3-IC.
# Usage: add this directory to PYTHONPATH before running `vllm serve`.
import importlib.abc
import importlib.util
import sys

_TARGETS = {"vllm.models.deepseek_v41.quant_config", "vllm.models.deepseek_v41.nvidia.model"}


def _patch(name, mod):
    if name.endswith(".quant_config"):
        def is_scale_e8m0(self):
            return list(getattr(self, "weight_block_size", None) or []) == [32, 32]
        mod.DeepseekV4FP8Config.is_scale_e8m0 = property(is_scale_e8m0)
    else:
        def _linear_scale_param_name(vllm_config, expert_dtype):
            qc = vllm_config.quant_config
            use_mxfp8 = (list(getattr(qc, "weight_block_size", None) or []) == [32, 32]
                         and bool(getattr(qc, "is_scale_e8m0", False)))
            return "weight_scale" if use_mxfp8 else "weight_scale_inv"
        mod._linear_scale_param_name = _linear_scale_param_name

        # Route routed-expert scales before the generic ``.scale`` rule.
        import re
        _orig_mapper = mod._make_deepseek_v4_weights_mapper

        def _make_deepseek_v4_weights_mapper(expert_dtype, linear_scale_name="weight_scale_inv"):
            m = _orig_mapper(expert_dtype, linear_scale_name)
            if expert_dtype != "fp4":
                regex = {re.compile(r"(\.experts\.\d+\.w[123])\.scale$"): r"\1.weight_scale_inv"}
                regex.update(m.orig_to_new_regex)
                m.orig_to_new_regex = regex
            return m
        mod._make_deepseek_v4_weights_mapper = _make_deepseek_v4_weights_mapper

        # DeepseekV4Model.load_weights views E8M0 expert scales as uint8, which is correct for MXFP4 experts only.
        # The FP8 MoE scale parameter is float32, so convert the scales to float32 first.
        import torch
        _orig_load = mod.DeepseekV4Model.load_weights

        def load_weights(self, weights):
            try:
                from vllm.config import get_current_vllm_config
                fp8_experts = get_current_vllm_config().quant_config.expert_dtype != "fp4"
            except Exception:
                fp8_experts = True
            print(f"[nex-n3-ic-patch] load_weights: fp8_experts={fp8_experts}", file=sys.stderr, flush=True)

            def _conv(it):
                n = 0
                for name, w in it:
                    if (fp8_experts and ".experts." in name and "weight_scale" in name
                            and w.dtype == torch.float8_e8m0fnu):
                        w = w.to(torch.float32); n += 1
                    yield name, w
                print(f"[nex-n3-ic-patch] converted {n} expert E8M0 scale tensors to float32", file=sys.stderr, flush=True)
            return _orig_load(self, _conv(weights))
        mod.DeepseekV4Model.load_weights = load_weights
    print(f"[nex-n3-ic-patch] patched {name}", file=sys.stderr, flush=True)


class _Loader(importlib.abc.Loader):
    def __init__(self, inner, name):
        self.inner, self.name = inner, name

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        _patch(self.name, module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in _TARGETS:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader, name)
        return spec


sys.meta_path.insert(0, _Finder())
