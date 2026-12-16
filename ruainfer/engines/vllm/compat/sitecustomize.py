# Copyright 2026 The RUAInfer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Worker-process compatibility guard for vLLM Qwen3-VL / Qwen3.5 video inputs."""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path
from typing import Any


def install_vllm_video_compat_guard(processing_utils_mod: Any = None) -> bool:
    """Patch ``ProcessorMixin.validate_inputs`` when ``videos`` is pre-popped by vLLM."""
    mod = processing_utils_mod
    if mod is None:
        try:
            import transformers.processing_utils as mod  # type: ignore[no-redef]
        except Exception:
            return False

    proc_cls = getattr(mod, "ProcessorMixin", None)
    orig_validate = getattr(proc_cls, "validate_inputs", None) if proc_cls else None
    if proc_cls is None or orig_validate is None:
        return False
    if getattr(orig_validate, "_ruainfer_video_compat", False):
        return True

    sig = inspect.signature(orig_validate)

    def _vllm_safe_validate(self: Any, *args: Any, **kwargs: Any) -> Any:
        vtok = getattr(self, "video_token", None)
        if vtok:
            try:
                bound = sig.bind_partial(self, *args, **kwargs)
            except TypeError:
                bound = None
            if (
                bound is not None
                and bound.arguments.get("videos") is None
                and bound.arguments.get("text") is not None
            ):
                txt = bound.arguments["text"]
                if isinstance(txt, str):
                    bound.arguments["text"] = txt.replace(vtok, "")
                elif isinstance(txt, list):
                    bound.arguments["text"] = [
                        item.replace(vtok, "") if isinstance(item, str) else item
                        for item in txt
                    ]
                return orig_validate(*bound.args, **bound.kwargs)
        return orig_validate(self, *args, **kwargs)

    _vllm_safe_validate._ruainfer_video_compat = True  # type: ignore[attr-defined]
    proc_cls.validate_inputs = _vllm_safe_validate
    return True


def _chain_downstream_sitecustomize() -> None:
    self_path = Path(__file__).resolve()
    for entry in list(sys.path):
        cand = Path(entry or ".") / "sitecustomize.py"
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved == self_path or not resolved.is_file():
            continue
        spec = importlib.util.spec_from_file_location(
            "_ruainfer_chained_sitecustomize", resolved
        )
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        break


install_vllm_video_compat_guard()
_chain_downstream_sitecustomize()
