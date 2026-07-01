#    Copyright 2024 Hao Zhang
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


from typing import List, Optional, Tuple, Union, Dict
import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss

import transformers
from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig, LlamaModel, LlamaForCausalLM

from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput

# from ...constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.model.llava_arch import LlavaMetaModel, LlavaMetaForCausalLM
#from transformers import Qwen2Config, Qwen2Model, Qwen2ForCausalLM

# from .qwen.modeling_qwen import QWenLMHeadModel, QWenModel
# from .qwen.configuration_qwen import QWenConfig

from llava.model.language_model.qwen2.modeling_qwen2 import Qwen2ForCausalLM, Qwen2Model
from llava.model.language_model.qwen2.configuration_qwen2 import Qwen2Config
import os


class LlavaQwenConfig(Qwen2Config):
    model_type = "llava_qwen"


class LlavaQwenModel(LlavaMetaModel, Qwen2Model):
    config_class = LlavaQwenConfig

    def __init__(self, config: Qwen2Config):
        super(LlavaQwenModel, self).__init__(config)


class LlavaQwenForCausalLM(Qwen2ForCausalLM, LlavaMetaForCausalLM):
    config_class = LlavaQwenConfig

    def __init__(self, config):
        # super(Qwen2ForCausalLM, self).__init__(config)
        Qwen2ForCausalLM.__init__(self, config)
        config.model_type = "llava_qwen"
        config.rope_scaling = None

        self.model = LlavaQwenModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # Initialize weights and apply final processing
        self.post_init()

        self.iter = 0

    def get_model(self):
        return self.model

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        return_dict: Optional[bool] = None,
        modalities: Optional[List[str]] = ["image"],
        dpo_forward: Optional[bool] = False,
        cache_position=None,
        user_token_id: torch.LongTensor = None,
        assistant_token_id: torch.LongTensor = None,
        im_start_token_id: torch.LongTensor = None,
        img_start_ind: torch.LongTensor = None,
        img_end_ind: torch.LongTensor = None,
        user_start_ind: torch.LongTensor = None,
        user_end_ind: torch.LongTensor = None,
        inputs_multi_projector: Dict = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        
        self.iter += 1
        if inputs_embeds is None:
            (input_ids, position_ids, \
            attention_mask, past_key_values, \
            inputs_embeds, labels, \
            img_start_ind, img_end_ind, \
            user_start_ind, user_end_ind, \
            inputs_multi_projector) = self.prepare_inputs_labels_for_multimodal(input_ids, position_ids,
            attention_mask, past_key_values,
            labels, images, modalities, image_sizes,
            user_token_id, assistant_token_id, im_start_token_id)

        if dpo_forward:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                img_start_ind=img_start_ind,
                img_end_ind=img_end_ind,
                user_start_ind = user_start_ind,
                user_end_ind = user_end_ind,
                inputs_multi_projector=inputs_multi_projector,
            )

            hidden_states = outputs[0]
            logits = self.lm_head(hidden_states)
            return logits, labels

        else:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                # user_token_id=user_token_id,
                # assistant_token_id=assistant_token_id,
                # im_start_token_id=im_start_token_id,
                img_start_ind=img_start_ind,
                img_end_ind=img_end_ind,
                user_start_ind = user_start_ind,
                user_end_ind = user_end_ind,
                inputs_multi_projector=inputs_multi_projector,
            )

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        image_sizes: Optional[torch.Tensor] = None,
        modalities: Optional[List[str]] = ["image"],
        user_token_id: torch.LongTensor = None,
        assistant_token_id: torch.LongTensor = None,
        im_start_token_id: torch.LongTensor = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        if images is not None:
            (inputs, position_ids, \
            attention_mask, _, \
            inputs_embeds, _, \
            img_start_ind, img_end_ind, \
            user_start_ind, user_end_ind, \
            inputs_multi_projector) = self.prepare_inputs_labels_for_multimodal(inputs, position_ids,
            attention_mask, None, None,
            images, modalities,
            image_sizes=image_sizes,
            user_token_id=user_token_id,
            assistant_token_id=assistant_token_id,
            im_start_token_id=im_start_token_id)
        else:
            inputs_embeds = self.get_model().embed_tokens(inputs)
            img_start_ind = None
            img_end_ind = None
            user_start_ind = None
            user_end_ind = None
            inputs_multi_projector = None
        # user_token_id: torch.LongTensor = None,
        # assistant_token_id: torch.LongTensor = None,
        # im_start_token_id: torch.LongTensor = None,
        kwargs['user_token_id'] = user_token_id.unsqueeze(0)
        kwargs['assistant_token_id'] = assistant_token_id.unsqueeze(0)
        kwargs['im_start_token_id'] = im_start_token_id.unsqueeze(0)
        kwargs['img_start_ind'] = img_start_ind
        kwargs['img_end_ind'] = img_end_ind
        kwargs['user_start_ind'] = user_start_ind
        kwargs['user_end_ind'] = user_end_ind
        kwargs['inputs_multi_projector'] = inputs_multi_projector
        return super().generate(position_ids=position_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds,
                **kwargs)

    def prepare_inputs_for_generation(self, 
        input_ids, past_key_values=None, 
        inputs_embeds=None, 
        user_token_id=None,
        assistant_token_id=None,
        im_start_token_id=None,
        img_start_ind=None,
        img_end_ind=None,
        user_start_ind=None,
        user_end_ind=None,
        inputs_multi_projector=None,
        **kwargs):
        images = kwargs.pop("images", None)
        image_sizes = kwargs.pop("image_sizes", None)
        # img_start_ind = kwargs.pop("img_start_ind", None)
        # img_end_ind = kwargs.pop("img_end_ind", None)
        # user_start_ind = kwargs.pop("user_start_ind", None)
        # user_end_ind = kwargs.pop("user_end_ind", None)
        inputs = super().prepare_inputs_for_generation(input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs)
        if images is not None:
            inputs["images"] = images
        if image_sizes is not None:
            inputs["image_sizes"] = image_sizes
        if img_start_ind is not None:
            inputs["img_start_ind"] = img_start_ind
        if img_end_ind is not None:
            inputs["img_end_ind"] = img_end_ind
        if user_start_ind is not None:
            inputs["user_start_ind"] = user_start_ind
        if user_end_ind is not None:
            inputs["user_end_ind"] = user_end_ind
        if user_token_id is not None:
            inputs["user_token_id"] = user_token_id
        if assistant_token_id is not None:
            inputs["assistant_token_id"] = assistant_token_id
        if im_start_token_id is not None:
            inputs["im_start_token_id"] = im_start_token_id
        if im_start_token_id is not None:
            inputs["inputs_multi_projector"] = inputs_multi_projector
        return inputs


AutoConfig.register("llava_qwen", LlavaQwenConfig)
AutoModelForCausalLM.register(LlavaQwenConfig, LlavaQwenForCausalLM)
