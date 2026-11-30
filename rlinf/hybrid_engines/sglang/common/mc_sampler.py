# Copyright 2026 The RLinf Authors.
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

"""SGLang Student sampling for multi-sample distillation."""

import torch
from sglang.srt.layers.sampler import Sampler


class MCSampler(Sampler):
    """Return independent draws from the same decode row as the emitted token."""

    def __init__(self, mc_k: int, effective_vocab_size: int):
        super().__init__()
        self.mc_k = mc_k
        self.effective_vocab_size = effective_vocab_size
        self._record_mc = False
        self._full_logprobs = None

    def forward(
        self,
        logits_output,
        sampling_info,
        return_logprob,
        top_logprobs_nums,
        token_ids_logprobs,
        positions,
    ):
        if return_logprob:
            if (
                sampling_info.is_all_greedy
                or sampling_info.need_top_p_sampling
                or sampling_info.need_top_k_sampling
                or sampling_info.need_min_p_sampling
            ):
                raise ValueError("MC-K requires untruncated categorical sampling")
            temperatures = sampling_info.temperatures
            if not torch.all(temperatures == 1.0):
                raise ValueError(
                    f"Expected MC-K sampling temperatures of 1.0, got {temperatures}"
                )
        self._record_mc = return_logprob
        try:
            return super().forward(
                logits_output,
                sampling_info,
                return_logprob,
                top_logprobs_nums,
                token_ids_logprobs,
                positions,
            )
        finally:
            self._full_logprobs = None
            self._record_mc = False

    def _preprocess_logits(self, logits, sampling_info):
        logits = super()._preprocess_logits(logits, sampling_info)
        if self._record_mc:
            self._full_logprobs = logits.float().log_softmax(-1)
        return logits

    def _attach_logprobs_to_output(
        self,
        logits_output,
        logprobs,
        top_logprobs_nums,
        token_ids_logprobs,
        sampling_info,
        batch_next_token_ids,
    ):
        logprobs = self._full_logprobs
        super()._attach_logprobs_to_output(
            logits_output,
            logprobs,
            top_logprobs_nums,
            token_ids_logprobs,
            sampling_info,
            batch_next_token_ids,
        )
        weights = logprobs[:, : self.effective_vocab_size].softmax(-1)
        ids = torch.multinomial(weights, self.mc_k - 1, replacement=True)
        scores = logprobs.gather(-1, ids)
        if logits_output.customized_info is None:
            logits_output.customized_info = {}
        # SGLang carries one entry per emitted token through retraction and HTTP.
        logits_output.customized_info.update(
            mc_extra_ids=ids.tolist(), mc_extra_logprobs=scores.tolist()
        )
