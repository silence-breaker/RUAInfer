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

"""1-token ``logprobs`` FastLogprobDecider built over ``LocalControlShim``."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import httpx

from ruainfer.orchestrator.metrics import RequestMetrics

if TYPE_CHECKING:
    from ruainfer.orchestrator.control_shim import LocalControlShim

_FAST_DECIDE_SYSTEM = (
    "You are a fast embodied robot classifier. Answer using ONLY the requested token."
)


def chat_completions_url(base_url: str) -> str:
    """Resolve the OpenAI ``/v1/chat/completions`` URL from a role base URL."""
    b = base_url.rstrip("/")
    if b.endswith("/chat/completions"):
        return b
    return f"{b}/chat/completions" if b.endswith("/v1") else f"{b}/v1/chat/completions"


def _norm_token(tok: str) -> str:
    return tok.strip().lower().strip(".:,;!?\"'()[]{}")


def _extract_top_logprobs(choice: Mapping[str, Any]) -> list[tuple[str, float]]:
    lp = choice.get("logprobs")
    if not isinstance(lp, Mapping):
        return []
    content = lp.get("content")
    if (
        not isinstance(content, list)
        or not content
        or not isinstance(content[0], Mapping)
    ):
        return []
    top = content[0].get("top_logprobs")
    out: list[tuple[str, float]] = []
    if isinstance(top, list):
        for item in top:
            if isinstance(item, Mapping) and isinstance(item.get("token"), str):
                raw_lp = item.get("logprob")
                if isinstance(raw_lp, (int, float)) and math.isfinite(float(raw_lp)):
                    out.append((item["token"], float(raw_lp)))
    if not out and isinstance(content[0].get("token"), str):
        raw_lp = content[0].get("logprob", 0.0)
        if isinstance(raw_lp, (int, float)) and math.isfinite(float(raw_lp)):
            out.append((content[0]["token"], float(raw_lp)))
    return out


def _score_question_reply(
    q: Mapping[str, Any], choice: Mapping[str, Any]
) -> dict[str, Any]:
    kind = str(q.get("kind") or "yes_no").strip().lower()
    name = str(q.get("name") or "question")
    msg = choice.get("message")
    raw_text = str(msg.get("content") or "") if isinstance(msg, Mapping) else ""
    tops = _extract_top_logprobs(choice)

    if kind == "yes_no":
        p_yes = p_no = 0.0
        for tok, lp in tops:
            nt = _norm_token(tok)
            prob = math.exp(max(-50.0, min(0.0, lp)))
            if nt in {"yes", "y", "true", "1"} or nt.startswith("yes"):
                p_yes += prob
            elif nt in {"no", "n", "false", "0"} or nt.startswith("no"):
                p_no += prob
        tot = p_yes + p_no
        if tot > 0.0:
            prob = max(0.0, min(1.0, p_yes / tot))
        else:
            nt = _norm_token(raw_text)
            prob = (
                1.0
                if nt.startswith(("yes", "true", "1"))
                else (0.0 if nt.startswith(("no", "false", "0")) else 0.5)
            )
        return {
            "name": name,
            "kind": "yes_no",
            "answer": prob >= 0.5,
            "probability": round(prob, 6),
        }

    if kind == "choice":
        opts = [str(o) for o in (q.get("options") or ())]
        if not opts:
            return {
                "name": name,
                "kind": "choice",
                "choice": raw_text.strip(),
                "probabilities": {},
            }
        letters = [chr(ord("A") + i) for i in range(len(opts))]
        weights = [0.0] * len(opts)
        for tok, lp in tops:
            nt = _norm_token(tok).upper()
            prob = math.exp(max(-50.0, min(0.0, lp)))
            for idx, (let, opt) in enumerate(zip(letters, opts)):
                if nt == let or nt == opt.strip().upper():
                    weights[idx] += prob
                    break
        tot = sum(weights)
        if tot > 0.0:
            probs = {opt: round(w / tot, 6) for opt, w in zip(opts, weights)}
            best_idx = max(range(len(opts)), key=lambda i: weights[i])
        else:
            nt = _norm_token(raw_text).upper()
            best_idx = next(
                (
                    idx
                    for idx, (let, opt) in enumerate(zip(letters, opts))
                    if nt.startswith(let) or opt.strip().upper() == nt
                ),
                0,
            )
            probs = {opt: (1.0 if i == best_idx else 0.0) for i, opt in enumerate(opts)}
        return {
            "name": name,
            "kind": "choice",
            "choice": opts[best_idx],
            "probabilities": probs,
        }

    if kind == "score":
        levels = max(2, min(10, int(q.get("levels") or 5)))
        weights = [0.0] * levels
        for tok, lp in tops:
            nt = _norm_token(tok)
            if nt.isdigit() and 0 <= int(nt) < levels:
                weights[int(nt)] += math.exp(max(-50.0, min(0.0, lp)))
        tot = sum(weights)
        if tot > 0.0:
            score = sum(k * w for k, w in enumerate(weights)) / tot
        else:
            nt = _norm_token(raw_text)
            score = float(int(nt)) if nt.isdigit() and 0 <= int(nt) < levels else 0.0
        return {"name": name, "kind": "score", "score": round(score, 6)}

    raise ValueError(f"unsupported decide question kind: {kind!r}")


class FastLogprobDecider:
    """1-token ``logprobs`` multimodal classifier built over ``LocalControlShim``."""

    def __init__(
        self,
        shim: LocalControlShim,
        *,
        metrics: RequestMetrics | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        self._shim = shim
        self._metrics = metrics
        self._timeout_s = float(timeout_s)

    @staticmethod
    def _question_prompt(
        q: Mapping[str, Any], *, text: str, state: Mapping[str, Any] | None
    ) -> str:
        kind = str(q.get("kind") or "yes_no").strip().lower()
        question_text = str(q.get("prompt") or q.get("question") or q.get("name") or "")
        parts: list[str] = []
        if text:
            parts.append(f"Context: {text}")
        if state:
            parts.append(
                f"State: {json.dumps(dict(state), ensure_ascii=False, default=str)}"
            )
        if kind == "yes_no":
            parts.append(
                f"Question: {question_text}\nReply with exactly one token: Yes or No."
            )
        elif kind == "choice":
            opts = [str(o) for o in (q.get("options") or ())]
            labeled = "\n".join(f"{chr(ord('A') + i)}. {o}" for i, o in enumerate(opts))
            parts.append(
                f"Question: {question_text}\nOptions:\n{labeled}\nReply with ONLY the single option letter."
            )
        elif kind == "score":
            levels = max(2, min(10, int(q.get("levels") or 5)))
            parts.append(
                f"Question: {question_text}\nReply with ONLY one integer from 0 to {levels - 1}."
            )
        else:
            raise ValueError(f"unsupported decide question kind: {kind!r}")
        return "\n".join(parts)

    def decide(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Evaluate typed questions via parallel 1-token ``logprobs`` VLM calls."""
        t0 = time.perf_counter()
        raw_qs = payload.get("questions")
        if not isinstance(raw_qs, list) or not raw_qs:
            raise ValueError("decide requires non-empty 'questions' list")
        questions = [q for q in raw_qs if isinstance(q, Mapping)]
        if len(questions) != len(raw_qs):
            raise ValueError("each entry in 'questions' must be a mapping")

        pref_role = str(payload.get("role") or "decider")
        base_url, model_id = self._shim.resolve_decider_upstream(pref_role)
        chat_url = chat_completions_url(base_url)

        text = str(payload.get("text") or "")
        raw_state = payload.get("state")
        state = raw_state if isinstance(raw_state, Mapping) else None
        media_blocks, mm_uuids, inj, hits = self._shim.build_decide_media(payload)
        if self._metrics is not None and inj:
            self._metrics.record_control_plane(
                vit_uuid_injections=inj,
                vit_uuid_cache_hits=hits,
            )

        def _eval_one(q: Mapping[str, Any]) -> dict[str, Any]:
            prompt_str = self._question_prompt(q, text=text, state=state)
            content: Any = (
                [{"type": "text", "text": prompt_str}, *media_blocks]
                if media_blocks
                else prompt_str
            )
            req_body: dict[str, Any] = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": _FAST_DECIDE_SYSTEM},
                    {"role": "user", "content": content},
                ],
                "temperature": 0.0,
                "max_tokens": 1,
                "logprobs": True,
                "top_logprobs": 5,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if mm_uuids:
                req_body["multi_modal_uuids"] = mm_uuids
            with httpx.Client(timeout=self._timeout_s, trust_env=False) as client:
                resp = client.post(chat_url, json=req_body)
                resp.raise_for_status()
                data = resp.json()
            choices = data.get("choices")
            if (
                not isinstance(choices, list)
                or not choices
                or not isinstance(choices[0], Mapping)
            ):
                raise RuntimeError(f"decide upstream returned empty choices: {data}")
            return _score_question_reply(q, choices[0])

        if len(questions) == 1:
            answers = [_eval_one(questions[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(questions))) as pool:
                answers = list(pool.map(_eval_one, questions))

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if self._metrics is not None:
            self._metrics.record_control_plane(decide_latency_ms=latency_ms)
            self._metrics.record(
                "decider",
                0,
                latency_ms=latency_ms,
                output_tokens=len(answers),
                ok=True,
            )
        return {
            "ok": True,
            "backend": f"ruainfer-logprob:{model_id}"
            if model_id
            else "ruainfer-logprob",
            "model": model_id,
            "latency_ms": latency_ms,
            "answers": answers,
        }


__all__ = ["FastLogprobDecider", "chat_completions_url"]
