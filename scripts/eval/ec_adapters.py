"""CPU-only contracts for the four pinned public evaluation recipes.

No constructor is executed here. The official wrappers load CUDA models or open
network clients in __init__, so runtime binding and GPU smoke remain separate.
"""
from copy import deepcopy


def adapter_spec(model, report_group):
    """Resolve family-dependent defaults without importing an inference backend."""
    if report_group not in {"collection", "combat", "gui"}:
        raise ValueError(f"Unknown report group: {report_group}")
    params = deepcopy(model["parameters"])
    overrides = params.pop("family_overrides", {})
    params.update(overrides.get(report_group, {}))
    name = model["id"]
    spec = {
        "adapter_id": f"{name}/{report_group}", "model_id": name,
        "report_group": report_group, "model_path": model["local_path"],
        "official_parameters": params, "prompt_contract": model["prompt_contract"],
        "sources": model["sources"], "runtime_verified": False,
        "pending": list(model["pending"]),
    }
    if name in {"openha_public_text", "crossagent_public_text"}:
        history = params["maximum_history_length"]
        # This expansion happens inside the pinned OpenHA.__init__, before the
        # VLMClient request. Preserve it; 1024 is only the constructor argument.
        effective = max(params["max_tokens"], 400 * (history + 1))
        spec.update(
            import_target="openagents.agents.openha:OpenHA",
            constructor_kwargs={
                "model_path": model["local_path"], "model_id": name,
                "model_url": "<assigned OpenAI-compatible /v1 endpoint>",
                "vlm_client_mode": "online", "output_mode": "text_action",
                "raw_action_type": "text", "system_message_tag": "text_action",
                "maximum_history_length": history, "action_chunk_len": 1,
                "temperature": params["temperature"], "top_p": params["top_p"],
                "top_k": params["top_k"], "max_tokens": params["max_tokens"],
                "instruction_type": "final", "enforce_format": False,
            },
            effective_max_output_tokens=effective,
            minimum_image_limit=history + 1,
            official_server_image_limit=params["server_image_limit"],
            official_server_max_model_len=params["max_model_len"],
            reset_call="reset(task_name=trial.task_name, instruction=task_config['task_description'])",
            action_call="get_action(obs=observation, info=info, verbose=False)",
            action_semantics="Official environment action; preserve wrapper history and action queue.",
        )
        spec["pending"].append(
            "Inject and log request-specific inference seed through VLMClient.extra_body; "
            "verify server receives it. Do not rely on Python random.seed for remote sampling."
        )
    elif name == "grow_public":
        spec.update(
            import_target="jarvisvla.evaluate.agent_wrapper:VLLM_AGENT (GROW namespace)",
            constructor_kwargs={
                "checkpoint_path": model["local_path"], "history_num": 0,
                "action_chunk_len": 4, "instruction_type": "normal",
                "temperature": params["temperature"],
            },
            effective_max_output_tokens=params["max_tokens"], minimum_image_limit=1,
            reset_call="reset()",
            action_call="forward([rgb_observation], [instruction], verbos=False, "
                        "need_crafting_table=task_config.get('need_crafting_table', False))",
            action_semantics="Reserved-token actions decoded by official wrapper; four-action queue. "
                             "Count actual env.step calls, not model generations, toward 600.",
        )
        spec["pending"].append(
            "Bind per-trial/per-request SamplingParams.seed without changing prompt or action conversion."
        )
    elif name == "jarvisvla_public":
        spec.update(
            import_target="original JarvisVLA jarvisvla.evaluate.agent_wrapper:VLLM_AGENT (isolated process)",
            constructor_kwargs={
                "checkpoint_path": model["local_path"],
                "base_url": "<assigned OpenAI-compatible /v1 endpoint>",
                "history_num": params["history_num"], "action_chunk_len": 1,
                "instruction_type": params["instruction_type"],
                "temperature": params["temperature"],
            },
            effective_max_output_tokens=params["max_tokens"],
            minimum_image_limit=params["history_num"] + 1,
            reset_call="reset()",
            action_call="forward([rgb_observation], [instruction], verbos=False, "
                        "need_crafting_table=task_config.get('need_crafting_table', False))",
            action_semantics="Use original OneActionTokenizer and processor wrapper; recipe-mode "
                             "GUI prompts include ingredients/layout. Keep first-step padded history.",
        )
        spec["pending"].append(
            "Inject request-specific seed into original OpenAI create call without altering other kwargs; "
            "a text snapshot alone is not an installed runnable JarvisVLA adapter."
        )
    else:
        raise ValueError(f"Unaudited baseline: {name}")
    spec["pending"].append(
        "Run the frozen 5-task x 2-repeat interface smoke, record actual prompts/images/actions, "
        "and compare initial environment config hashes before full evaluation."
    )
    return spec
