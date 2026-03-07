import torch
from ..attention import RotaryEmbeddingESM, ATTN_FORWRAD


def huggingface_forward(forward):
    def hf_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        assert not output_attentions
        num_heads = self.num_heads if hasattr(self, 'num_heads') else self.config.num_attention_heads
        num_key_value_heads = self.num_key_value_heads if hasattr(self, 'num_key_value_heads') else self.config.num_key_value_heads
        head_dim = self.head_dim if hasattr(self, 'head_dim') else (self.config.hidden_size // num_heads)

        # Some transformers versions (flash attention path) pass 2D
        # (seq_len, hidden) instead of 3D (batch, seq, hidden).
        squeezed = hidden_states.dim() == 2
        if squeezed:
            hidden_states = hidden_states.unsqueeze(0)

        # Use _inf_llm_rope stored on this module — avoids passing the
        # RotaryEmbeddingESM object through position_ids, which confuses
        # newer transformers decoder layers that expect an integer tensor.
        o, self._inf_llm_cache = forward(
            self, hidden_states, hidden_states,
            self._inf_llm_rope,  # InfLLM's rotary embedding
            True,                # InfLLM always requires use_cache=True
            self._inf_llm_cache,
            self.q_proj, self.k_proj, self.v_proj, self.o_proj,
            head_dim, num_heads, num_key_value_heads
        )

        if squeezed:
            o = o.squeeze(0)

        # Return 2 values to match transformers >= 4.46 attention API:
        # (attn_output, attn_weights=None)
        return o, None

    return hf_forward


def patch_hf(
    model,
    attn_type: str = "inf_llm",
    attn_kwargs: dict = {},
    base=None,
    distance_scale=None,
    **kwargs
):
    attn_kwargs.update(kwargs)
    from transformers import LlamaForCausalLM, MistralForCausalLM, Qwen2ForCausalLM
    from transformers.models.llama.modeling_llama import LlamaAttention, LlamaModel, BaseModelOutputWithPast
    from transformers.models.mistral.modeling_mistral import MistralAttention, MistralModel
    from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention, Qwen2Model

    def model_forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        *args,
        **kwargs
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both decoder_input_ids and decoder_inputs_embeds at the same time")
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape
        elif inputs_embeds is not None:
            batch_size, seq_length, _ = inputs_embeds.shape
        else:
            raise ValueError("You have to specify either decoder_input_ids or decoder_inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
            if hasattr(self, "config") and hasattr(self.config, "scale_emb"):
                inputs_embeds = inputs_embeds * self.config.scale_emb

        # Reset per-layer InfLLM caches when starting a new sequence
        if past_key_values is None:
            for layer in self.layers:
                layer.self_attn._inf_llm_cache = None

        # Compute proper integer position_ids for the decoder layer.
        # The decoder layer uses these for its standard rotary embedding
        # computation (which our hf_forward will ignore in favour of
        # _inf_llm_rope stored on each attention module).
        if position_ids is None:
            device = inputs_embeds.device
            position_ids = torch.arange(seq_length, device=device).unsqueeze(0).expand(batch_size, -1)

        hidden_states = inputs_embeds
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        for decoder_layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            # Pass use_cache=False — InfLLM manages its own cache internally
            # via _inf_llm_cache on each attention module, so we don't need
            # the standard transformers cache to be returned from the layer.
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                output_attentions=output_attentions,
                use_cache=False,
            )

            hidden_states = layer_outputs[0]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        # Collect InfLLM ContextManagers as the pkv so model.generate()
        # knows the cache is live and won't reset on the next step.
        pkv = tuple(layer.self_attn._inf_llm_cache for layer in self.layers) if use_cache else None

        if not return_dict:
            return tuple(v for v in [hidden_states, pkv, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=pkv,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )

    forward = huggingface_forward(ATTN_FORWRAD[attn_type](**attn_kwargs))

    if isinstance(model, LlamaForCausalLM):
        Attention = model.model.layers[0].self_attn.__class__
        Model = model.model.__class__
    elif isinstance(model, MistralForCausalLM):
        Attention = model.model.layers[0].self_attn.__class__
        Model = model.model.__class__
    elif isinstance(model, Qwen2ForCausalLM):
        Attention = model.model.layers[0].self_attn.__class__
        Model = model.model.__class__
    elif model.__class__.__name__ == "MiniCPMForCausalLM":
        Attention = model.model.layers[0].self_attn.__class__
        Model = model.model.__class__
    else:
        raise ValueError("Only supports llama, mistral and qwen2 models.")

    if hasattr(model.config, 'rope_parameters') and model.config.rope_parameters:
        base = model.config.rope_parameters.get('rope_theta', 10000.0)
    else:
        base = getattr(model.config, 'rope_theta', 10000.0)
    distance_scale = distance_scale if distance_scale is not None else 1.0
    head_dim = getattr(
        model.config, 'head_dim',
        model.config.hidden_size // model.config.num_attention_heads
    )
    rope = RotaryEmbeddingESM(head_dim, base, distance_scale)
    model.model.position_bias = rope  # keep for backward compat with chat.py

    def set_forward(m):
        if isinstance(m, Attention):
            m._old_forward = m.forward
            m._inf_llm_cache = None        # per-layer InfLLM ContextManager
            m._inf_llm_rope = rope         # InfLLM rotary embedding
            m.forward = forward.__get__(m, Attention)

    model.apply(set_forward)

    model.model._old_forward = model.model.forward
    model.model.forward = model_forward.__get__(model.model, Model)

    return model
