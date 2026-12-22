llm_sampling_params = {
    "qwen3": {
        # recommended parameters for Qwen3-0.6B from https://huggingface.co/Qwen/Qwen3-0.6B#best-practices
        "thinking": {
            "max_tokens": 32768,
            "temperature": 0.6, # tune
            "top_p": 0.95, # tune
            "top_k": 20, # tune
        },
        "non_thinking": {
            "max_tokens": 256,
            "temperature": 0.7, # tune
            "top_p": 0.8, # tune
            "top_k": 20, # tune
        },
    },
    "qwen3-vl": {
        "thinking": {}, # default params
        "non_thinking": {},
        },
    "qwen3.8": {
        # Qwen/Qwen3.8-27B: a dense 27B NATIVE vision-language model (model_type qwen3_5), thinking on by default,
        # disabled per request with chat_template_kwargs.enable_thinking=false (the toggle every VLM call here sends).
        # Recommended parameters from https://huggingface.co/Qwen/Qwen3.8-27B (model card): thinking temperature 1.0 /
        # top_p 0.95 / top_k 20 / presence_penalty 0.0; non-thinking temperature 0.7 / top_p 0.80 / top_k 20 /
        # presence_penalty 1.5 (min_p 0.0, repetition_penalty 1.0 = the defaults). max_tokens here are this suite's
        # defaults for callers that pass none (the arms pass their own); the card allows 131,072 output tokens.
        # presence_penalty is sent whenever an entry defines it, on sampled AND greedy calls (without it the greedy
        # Qwen3.8 proposer ran away in ~5 % of its rounds).
        "thinking": {
            "max_tokens": 32768,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": 0.0,
        },
        "non_thinking": {
            "max_tokens": 4096,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "presence_penalty": 1.5,
        },
    },
    "qwen3.5": {
         # recommended parameters for Qwen3.5-122B-A10B-GPTQ-Int4 from https://huggingface.co/Qwen/Qwen3.5-122B-A10B-GPTQ-Int4
        "thinking": {
            "max_tokens": 81920,
            "temperature": 1.0, 
            "top_p": 0.95, 
            "top_k": 20, 
            "presence_penalty":1.5,

        },
        "non_thinking": None, # decide if "Instruct (or non-thinking) mode for general tasks" or "Instruct (or non-thinking) mode for reasoning tasks" parameters are more appropriate
    },
    "deepseek": {
        "thinking": None,  # not yet supported
        "non_thinking": { # parameters for r1 according to https://huggingface.co/RedHatAI/DeepSeek-R1-Distill-Llama-70B-FP8-dynamic
            "max_tokens": 256,
            "temperature": 0.6,
            "top_p": None,
            "top_k": None,
        },
    },
    "gpt-oss" : {
        "thinking": {
            "max_tokens": None,
            "temperature": None,
            "top_p": None,
            "top_k": None,
            "reasoning_effort": None,
            },
        "non_thinking": {
            "max_tokens": None,
            "temperature": None,
            "top_p": None,
            "top_k": None,
            },
        },
    "glm": {
        "thinking": {
            "max_tokens": 32768,
            "temperature": 1., # from https://huggingface.co/zai-org/GLM-4.6-FP8
            "top_p": 0.95,
            "top_k": 40,
        },
        "non_thinking": { # guessed parameters
            "max_tokens": 256,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
        },
    },
}
