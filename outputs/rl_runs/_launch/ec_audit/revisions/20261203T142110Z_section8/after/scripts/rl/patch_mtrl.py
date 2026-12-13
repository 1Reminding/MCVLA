"""给 MTRL（CrossAgent 的 verl-agent）打 MCVLA 补丁。可重复执行：已打过的补丁会跳过。

改动（全部带 "MCVLA patch" 标记）：
  env_manager.py   make_envs 支持 env.env_name=minecraft_grow（GROW 环境与提示词）；
                   mix_action_system_prompt 导入失败时用空字符串（旧版 OpenHA 没有）
  rollout_loop.py  1) 构造提示词时按 env.add_generation_prompt 决定是否加 assistant 起始符（GROW 评测时有）
                   2) env.disable_openha_format_penalty=True 时不扣 OpenHA 格式分（GROW 输出没有 Motion/Action 标签）
                   3) 把 info 中的 phi_traj / phase_traj 与轮序号 turn_idx 写入 batch
  ray_trainer.py   新增优势估计 grow 与 phi_seg；它们和 GiGPO 一样先计算逐轮折扣回报
用法：python scripts/rl/patch_mtrl.py [MTRL 目录]
"""
import sys
from pathlib import Path

MTRL = Path(sys.argv[1]) if len(sys.argv) > 1 else \
    Path("/mnt/liyang/xingqinghua/MCVLA/third_party/GROW/third_party/OpenHA/CrossAgent/MTRL")
TAG = "MCVLA patch"


def patch(rel: str, edits: list[tuple[str, str]]):
    p = MTRL / rel
    s = p.read_text(encoding="utf-8")
    changed = 0
    for e in edits:
        old, new = e[0], e[1]
        done = e[2] if len(e) > 2 else None  # 可选：已打过的标志（后面的补丁可能又改了 new 的一部分）
        if new in s or (done is not None and done in s):
            continue  # 已打过
        if old not in s:
            raise SystemExit(f"[{rel}] anchor not found:\n{old}")
        s = s.replace(old, new, 1)
        changed += 1
    # 只在确实改了时才写：两个槽位同时启动时都会跑本脚本，无条件重写会让另一个进程读到写了一半的文件
    # （表现为某一份评测第一次启动后立刻退出、第二次正常）
    if changed:
        p.write_text(s, encoding="utf-8")
    print(f"{rel}: {changed} edit(s) applied")


# Section8 monitoring is opt-in and runs before the next rollout can start.
# It only observes already-computed metrics/validation; policy math is unchanged.
patch("verl/trainer/ppo/ray_trainer.py", [(
    "            logger.log(data=val_metrics, step=self.global_steps)\n",
    "            logger.log(data=val_metrics, step=self.global_steps)\n"
    "            if __import__('os').environ.get('MCVLA_EC_HEALTH_STAGE'):  # MCVLA EC8\n"
    "                from mcvla.rl.ec_health import after_initial_validation\n"
    "                after_initial_validation()\n",
), (
    "                logger.log(data=metrics, step=self.global_steps)\n",
    "                logger.log(data=metrics, step=self.global_steps)\n"
    "                if __import__('os').environ.get('MCVLA_EC_HEALTH_STAGE'):  # MCVLA EC8\n"
    "                    from mcvla.rl.ec_health import after_update\n"
    "                    after_update(metrics, self.global_steps)\n",
)])


patch("agent_system/environments/env_manager.py", [(
    "from openagents.agents.utils.system_prompt import mix_action_system_prompt\n",
    "try:  # " + TAG + ": GROW 子模块里的 OpenHA 版本较旧，没有这个提示词；GROW 环境不使用它\n"
    "    from openagents.agents.utils.system_prompt import mix_action_system_prompt\n"
    "except ImportError:\n"
    "    mix_action_system_prompt = \"\"\n",
), (
    "    # check if config.env.rollout.n is an integer\n",
    f"    if str(config.env.env_name).lower() == \"minecraft_grow\":  # {TAG}\n"
    "        from mcvla.rl.grow_manager import build_grow_envs\n"
    "        return build_grow_envs(config)\n"
    "    # check if config.env.rollout.n is an integer\n",
)])

patch("agent_system/multi_turn_rollout/rollout_loop.py", [
    ("            #add_generation_prompt=True,\n",
     f"            add_generation_prompt=bool(self.config.env.get(\"add_generation_prompt\", False)),  # {TAG}\n"),
    ("                            reward = float(reward) - 0.1\n",
     "                            reward = float(reward) - (0.0 if self.config.env.get(\"disable_openha_format_penalty\", False) else 0.1)"
     f"  # {TAG}\n"),
    ("                    ntb[\"action_dist\"] = _to_singleton_field(action_dist[env_id].copy())\n",
     "                    ntb[\"action_dist\"] = _to_singleton_field(action_dist[env_id].copy())\n"
     f"                    # {TAG}: Φ 轨迹（只在一局最后一步非空）与轮序号\n"
     "                    _phi = np.empty(1, dtype=object); _phi[0] = info.get(\"phi_traj\") if isinstance(info, dict) else None\n"
     "                    _pha = np.empty(1, dtype=object); _pha[0] = info.get(\"phase_traj\") if isinstance(info, dict) else None\n"
     "                    ntb[\"phi_traj\"] = _phi\n"
     "                    ntb[\"phase_traj\"] = _pha\n"
     "                    ntb[\"turn_idx\"] = _to_singleton_field(int(episode_lengths[env_id]) - 1)\n"),
    # 异步循环的组大小取自环境本身（验证环境的组大小是 1，而 config.env.rollout.n 是训练的组大小）
    ("        if hasattr(envs, \"num_envs\"):\n"
     "            num_envs = envs.num_envs * self.config.env.rollout.n if getattr(self.config.env.rollout, \"n\", 0) > 0 else envs.num_envs\n",
     f"        _grp_n = int(getattr(getattr(envs, \"envs\", None), \"group_n\", 0) or self.config.env.rollout.n)  # {TAG}\n"
     "        if hasattr(envs, \"num_envs\"):\n"
     "            num_envs = envs.num_envs * _grp_n if _grp_n > 0 else envs.num_envs\n"),
    ("        if getattr(self.config.env.rollout, \"n\", 0) > 0:\n"
     "            gen_batch = gen_batch.repeat(repeat_times=self.config.env.rollout.n, interleave=True)\n",
     f"        if _grp_n > 0:  # {TAG}\n"
     "            gen_batch = gen_batch.repeat(repeat_times=_grp_n, interleave=True)\n"),
    ("        if getattr(self.config.env.rollout, \"n\", 0) > 0:\n"
     "            uid_batch = []\n"
     "            for i in range(batch_size):\n"
     "                if i % self.config.env.rollout.n == 0:\n",
     f"        if _grp_n > 0:  # {TAG}\n"
     "            uid_batch = []\n"
     "            for i in range(batch_size):\n"
     "                if i % _grp_n == 0:\n"),
    # 环境单步并行化：原实现在主循环里逐个阻塞调用 envs.step_one，所有 env 的步进被串行化
    # （实测总吞吐恒定约 7 轮/秒，与 env 数无关）。改为交给线程池，完成后执行与原来完全相同的记账代码。
    ("        reset_futures = {}  # env_id -> Future\n",
     "        reset_futures = {}  # env_id -> Future\n"
     f"        step_executor = ThreadPoolExecutor(max_workers=max(1, batch_size))  # {TAG}\n"
     f"        step_futures = {{}}  # {TAG}: env_id -> (Future, 推理输出, 文本动作)\n"),
    ("            for env_id in finished_envs:\n"
     "                req = pending.pop(env_id)\n"
     "\n"
     "                try:\n"
     "                    out = req.result  # 期望为 dict\n",
     f"            # {TAG}: 推理完成 → 解码动作并把环境单步提交到线程池\n"
     "            for env_id in finished_envs:\n"
     "                req = pending.pop(env_id)\n"
     "                try:\n"
     "                    _out = req.result\n"
     "                    if _out is None:\n"
     "                        raise RuntimeError(\"Inference result is None\")\n"
     "                    _ta = _decode_action(self.tokenizer, _out.batch['responses'])\n"
     "                    step_futures[env_id] = (step_executor.submit(envs.step_one, env_id, _ta), _out, _ta)\n"
     "                except Exception as e:\n"
     "                    import traceback\n"
     "                    traceback.print_exc()\n"
     "                    is_done[env_id] = True\n"
     "                    total_infos[env_id].append({\"error\": str(e), \"stage\": \"inference\"})\n"
     "                any_event = True\n"
     f"            # {TAG}: 环境单步完成 → 原来的记账逻辑\n"
     "            finished_envs = [e for e, (f, _, _) in list(step_futures.items()) if f.done()]\n"
     "            for env_id in finished_envs:\n"
     "                _fut, _out, _ta = step_futures.pop(env_id)\n"
     "\n"
     "                try:\n"
     "                    out = _out  # 期望为 dict\n",
     "# MCVLA patch: 推理完成 → 解码动作并把环境单步提交到线程池"),
    ("                    next_obs, reward, done, info = envs.step_one(env_id, text_action)\n",
     f"                    next_obs, reward, done, info = _fut.result()  # {TAG}: 已在线程池中执行\n"),
    ("            if is_done.all() and (not pending) and (not reset_futures):\n",
     f"            if is_done.all() and (not pending) and (not reset_futures) and (not step_futures):  # {TAG}\n"),
    ("        executor.shutdown(wait=True, cancel_futures=True)\n",
     "        executor.shutdown(wait=True, cancel_futures=True)\n"
     f"        step_executor.shutdown(wait=True)  # {TAG}\n"),
    # 验证也走异步循环：同步循环 vanilla_multi_turn_loop 未维护（里面有无条件的 breakpoint()）
    ("        else:\n            # Vanilla Sampling",
     f"        elif str(self.config.env.env_name).lower() == \"minecraft_grow\":  # {TAG}\n"
     "            total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, finished_ratio = \\\n"
     "                self.async_dynamic_multi_turn_loop(gen_batch=gen_batch, actor_rollout_wg=actor_rollout_wg, envs=envs)\n"
     "        else:\n            # Vanilla Sampling"),
])

patch("verl/trainer/main_ppo.py", [(
    "            address='auto',\n",
    f"            address=os.environ.get(\"RAY_ADDRESS\") or None,  # {TAG}: 未指定时在进程内启动本地集群\n",
), (
    "            num_cpus=config.ray_init.num_cpus,\n        )\n",
    "            num_cpus=config.ray_init.num_cpus,\n"
    f"            # {TAG}: /dev/shm 只有 16GB，每个本地集群默认都按 16GB 分配对象存储，两个实验同时跑会 SIGBUS；\n"
    "            # 设置 MCVLA_PLASMA_DIR 时把对象存储放到磁盘目录（由页缓存支撑），大小由 MCVLA_OBJ_STORE_GB 给出\n"
    "            object_store_memory=int(float(os.environ[\"MCVLA_OBJ_STORE_GB\"]) * 2**30) if os.environ.get(\"MCVLA_OBJ_STORE_GB\") else None,\n"
    "            _plasma_directory=os.environ.get(\"MCVLA_PLASMA_DIR\") or None,\n"
    "        )\n",
)])
_mp = MTRL / "verl/trainer/main_ppo.py"
if "\nimport os\n" not in _mp.read_text(encoding="utf-8"):
    _mp.write_text("import os  # " + TAG + "\n" + _mp.read_text(encoding="utf-8"), encoding="utf-8")

patch("agent_system/multi_turn_rollout/utils.py", [(
    "        dup_indices = np.random.choice(bs, to_add, replace=False)\n",
    f"        dup_indices = np.random.choice(bs, to_add, replace=bool(to_add > bs))  # {TAG}: 小批量时允许重复抽样\n",
)])

patch("verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py", [(
    "            enable_sleep_mode=False,  #TRUE?\n",
    f"            enable_sleep_mode=True,  # {TAG}: 后面会调用 sleep()/wake_up() 在 FSDP 与 vLLM 之间切换显存\n",
)])

patch("verl/trainer/ppo/ray_trainer.py", [
    ("    GiGPO = 'gigpo'\n",
     "    GiGPO = 'gigpo'\n"
     f"    GROW = 'grow'  # {TAG}\n"
     f"    PHI_SEG = 'phi_seg'  # {TAG}\n"),
    ("            AdvantageEstimator.GiGPO\n        ]:",
     f"            AdvantageEstimator.GiGPO, AdvantageEstimator.GROW, AdvantageEstimator.PHI_SEG  # {TAG}\n        ]:",
     "AdvantageEstimator.GiGPO, AdvantageEstimator.GROW, AdvantageEstimator.PHI_SEG"),
    ("                    if self.config.algorithm.adv_estimator == AdvantageEstimator.GiGPO:\n",
     "                    if self.config.algorithm.adv_estimator in (AdvantageEstimator.GiGPO, AdvantageEstimator.GROW,"
     f" AdvantageEstimator.PHI_SEG):  # {TAG}\n",
     "adv_estimator in (AdvantageEstimator.GiGPO, AdvantageEstimator.GROW,"),
    ("                            gigpo_mode=self.config.algorithm.gigpo.mode,\n                        )\n",
     "                            gigpo_mode=self.config.algorithm.gigpo.mode,\n"
     f"                            phi_cfg=self.config.algorithm.get(\"phi\", None),  # {TAG}\n"
     "                        )\n"),
    ("                    # update critic\n                    if self.use_critic:\n",
     f"                    # {TAG}: 优势已在全部样本上算好；更新时随机抽取固定行数，各对照组更新量相同\n"
     "                    _mur = int(self.config.algorithm.get(\"max_update_rows\", 0) or 0)\n"
     "                    if _mur and len(batch) > _mur:\n"
     "                        _idx = np.sort(np.random.RandomState(self.global_steps).choice(len(batch), _mur, replace=False))\n"
     "                        metrics[\"mcvla/rows_before_subsample\"] = len(batch)\n"
     "                        batch = batch.select_idxs(_idx)\n"
     "                    # update critic\n                    if self.use_critic:\n",
     "# MCVLA e4: only real rows can enter uniform sampling"),
    ("    else:\n        raise NotImplementedError\n    return data",
     f"    elif adv_estimator == AdvantageEstimator.GROW:  # {TAG}\n"
     "        from mcvla.rl.advantage import grow_advantage\n"
     "        advantages, returns = grow_advantage(data.batch['step_rewards'], data.batch['response_mask'],\n"
     "                                             data.non_tensor_batch['uid'])\n"
     "        data.batch['advantages'] = advantages\n"
     "        data.batch['returns'] = returns\n"
     f"    elif adv_estimator == AdvantageEstimator.PHI_SEG:  # {TAG}\n"
     "        from mcvla.rl.advantage import phi_seg_advantage\n"
     "        pc = kwargs.get('phi_cfg') or {}\n"
     "        advantages, returns, stats = phi_seg_advantage(\n"
     "            data.batch['step_rewards'], data.batch['response_mask'], data.non_tensor_batch['uid'],\n"
     "            data.non_tensor_batch['traj_uid'], data.non_tensor_batch['turn_idx'],\n"
     "            data.non_tensor_batch['phi_traj'], data.non_tensor_batch['phase_traj'],\n"
     "            lam=float(pc.get('lam', 0.3)), time_cost=float(pc.get('time_cost', 0.002)),\n"
     "            max_seg_turns=int(pc.get('max_seg_turns', 5)))\n"
     "        print('[phi_seg]', stats)\n"
     "        data.batch['advantages'] = advantages\n"
     "        data.batch['returns'] = returns\n"
     "    else:\n        raise NotImplementedError\n    return data",
     f"    elif adv_estimator == AdvantageEstimator.GROW:  # {TAG}\n"),
    # phi_seg 合成后组内重新归一化（第二轮试点：消除优势量级不同带来的步长差异）
    ("            max_seg_turns=int(pc.get('max_seg_turns', 5)))\n",
     "            max_seg_turns=int(pc.get('max_seg_turns', 5)),\n"
     f"            renorm=bool(pc.get('renorm', False)))  # {TAG}\n"),
    # 消融 phi_pbrs：普通势函数塑形（在上面已打的补丁基础上再加）
    (f"    PHI_SEG = 'phi_seg'  # {TAG}\n",
     f"    PHI_SEG = 'phi_seg'  # {TAG}\n    PHI_PBRS = 'phi_pbrs'  # {TAG}\n"),
    # 第三个元素：后面的 msv 补丁会在这两处再加一项，加过之后这里的 new 不再原样出现，用它判断「已打过」
    (f"AdvantageEstimator.GROW, AdvantageEstimator.PHI_SEG  # {TAG}\n        ]:",
     f"AdvantageEstimator.GROW, AdvantageEstimator.PHI_SEG, AdvantageEstimator.PHI_PBRS  # {TAG}\n        ]:",
     f"AdvantageEstimator.PHI_PBRS, AdvantageEstimator.MSV  # {TAG}\n        ]:"),
    (f"AdvantageEstimator.GROW, AdvantageEstimator.PHI_SEG):  # {TAG}\n",
     f"AdvantageEstimator.GROW, AdvantageEstimator.PHI_SEG, AdvantageEstimator.PHI_PBRS):  # {TAG}\n",
     f"AdvantageEstimator.PHI_PBRS, AdvantageEstimator.MSV):  # {TAG}\n"),
    (f"    elif adv_estimator == AdvantageEstimator.PHI_SEG:  # {TAG}\n",
     f"    elif adv_estimator == AdvantageEstimator.PHI_PBRS:  # {TAG}\n"
     "        from mcvla.rl.advantage import phi_pbrs_advantage\n"
     "        pc = kwargs.get('phi_cfg') or {}\n"
     "        advantages, returns, stats = phi_pbrs_advantage(\n"
     "            data.batch['step_rewards'], data.batch['response_mask'], data.non_tensor_batch['uid'],\n"
     "            data.non_tensor_batch['traj_uid'], data.non_tensor_batch['turn_idx'],\n"
     "            data.non_tensor_batch['phi_traj'], data.non_tensor_batch['phase_traj'],\n"
     "            lam=float(pc.get('lam', 1.0)))\n"
     "        print('[phi_pbrs]', stats)\n"
     "        data.batch['advantages'] = advantages\n"
     "        data.batch['returns'] = returns\n"
     f"    elif adv_estimator == AdvantageEstimator.PHI_SEG:  # {TAG}\n"),
])

# v3：里程碑价值信用 msv（docs/credit_design_v3_20261121.md）。在上面已打的补丁基础上再加。
# 插入位置都放在前面补丁的 new 文本之外，保证前面的补丁仍能认出自己「已打过」（可重复执行）。
patch("agent_system/multi_turn_rollout/rollout_loop.py", [
    ("                    ntb[\"turn_idx\"] = _to_singleton_field(int(episode_lengths[env_id]) - 1)\n",
     "                    ntb[\"turn_idx\"] = _to_singleton_field(int(episode_lengths[env_id]) - 1)\n"
     "                    _ms = np.empty(1, dtype=object); _ms[0] = info.get(\"ms_traj\") if isinstance(info, dict) else None"
     f"  # {TAG}\n"
     "                    ntb[\"ms_traj\"] = _ms\n"),
])
patch("verl/trainer/ppo/ray_trainer.py", [
    (f"    PHI_PBRS = 'phi_pbrs'  # {TAG}\n",
     f"    PHI_PBRS = 'phi_pbrs'  # {TAG}\n    MSV = 'msv'  # {TAG}\n"),
    (f"AdvantageEstimator.GROW, AdvantageEstimator.PHI_SEG, AdvantageEstimator.PHI_PBRS  # {TAG}\n        ]:",
     f"AdvantageEstimator.GROW, AdvantageEstimator.PHI_SEG, AdvantageEstimator.PHI_PBRS, AdvantageEstimator.MSV  # {TAG}\n        ]:"),
    (f"AdvantageEstimator.GROW, AdvantageEstimator.PHI_SEG, AdvantageEstimator.PHI_PBRS):  # {TAG}\n",
     f"AdvantageEstimator.GROW, AdvantageEstimator.PHI_SEG, AdvantageEstimator.PHI_PBRS, AdvantageEstimator.MSV):  # {TAG}\n"),
    ("                            step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,\n",
     "                            step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,\n"
     f"                            msv_cfg=self.config.algorithm.get(\"msv\", None),  # {TAG}\n"),
    (f"    elif adv_estimator == AdvantageEstimator.PHI_PBRS:  # {TAG}\n",
     f"    elif adv_estimator == AdvantageEstimator.MSV:  # {TAG}\n"
     "        from mcvla.rl.advantage import msv_advantage\n"
     "        mc = kwargs.get('msv_cfg') or {}\n"
     "        _fr = str(mc.get('fixed_rho', '') or '')\n"
     "        _fr = {k: float(v) for k, v in (x.split(':') for x in _fr.split(',') if ':' in x)} or None\n"
     "        advantages, returns, stats = msv_advantage(\n"
     "            data.batch['step_rewards'], data.batch['response_mask'], data.non_tensor_batch['uid'],\n"
     "            data.non_tensor_batch['traj_uid'], data.non_tensor_batch['turn_idx'],\n"
     "            data.non_tensor_batch['ms_traj'], gamma=float(gamma),\n"
     "            gae_lambda=float(mc.get('gae_lambda', 0.95)), beta=float(mc.get('beta', 1.0)),\n"
     "            kappa=float(mc.get('kappa', 4.0)), sigma_floor=float(mc.get('sigma_floor', 0.25)),\n"
     "            rho_min=float(mc.get('rho_min', 0.1)), fixed_rho=_fr, renorm=bool(mc.get('renorm', True)))\n"
     "        print('[msv]', stats)\n"
     "        data.batch['advantages'] = advantages\n"
     "        data.batch['returns'] = returns\n"
     f"    elif adv_estimator == AdvantageEstimator.PHI_PBRS:  # {TAG}\n",
     # 已打过的标志：第四轮的补丁会改掉上面 new 里的最后一个参数行，之后 new 不再原样出现
     f"    elif adv_estimator == AdvantageEstimator.MSV:  # {TAG}\n"),
])

# 第四轮：价值估计方式 value_mode（shrink = 第三轮 v3；lift = 任务内提升量 + 按结果方差加权的族级迁移）
patch("verl/trainer/ppo/ray_trainer.py", [
    ("            rho_min=float(mc.get('rho_min', 0.1)), fixed_rho=_fr, renorm=bool(mc.get('renorm', True)))\n",
     "            rho_min=float(mc.get('rho_min', 0.1)), fixed_rho=_fr, renorm=bool(mc.get('renorm', True)),\n"
     f"            value_mode=str(mc.get('value_mode', 'shrink')))  # {TAG}\n"),
])

# 闭环实验：循环内特权提示的提示词替换 + 反事实信用加权（docs/closed_loop_plan_20261124.md 第 3 节）。
# 只在 MCVLA_PROMPT_SWAP=1 时生效；不设时行为与之前完全相同（对照组 R0 / R1 不受影响）。
# rollout：带提示的局用带提示的提示词生成动作，但写入训练 batch 的是「不带提示的提示词 + 同一个动作」（训练的是评测时的策略）；
#          带提示的提示词另存为 hint_input_ids / hint_attention_mask / hint_position_ids，mc_hinted 标记这一行。
patch("agent_system/multi_turn_rollout/rollout_loop.py", [
    ("    def preprocess_batch(\n",
     f"    def _mcvla_swap_prompt(self, out, env_id, ob, gen_batch):  # {TAG}\n"
     "        \"\"\"把一步的推理输出改成不带提示的提示词；带提示的版本存到 hint_* 里。ob 没有 plain_text 时只复制一份。\"\"\"\n"
     "        import torch\n"
     "        hinted = bool(ob is not None and ob.get('plain_text') is not None)\n"
     "        for k in ('input_ids', 'attention_mask', 'position_ids'):\n"
     "            out.batch['hint_' + k] = out.batch[k].clone()\n"
     "        if hinted:\n"
     "            row = self.preprocess_single_sample(item=env_id, gen_batch=gen_batch,\n"
     "                obs={'text': {env_id: ob['plain_text']}, 'image': {env_id: ob['image']}, 'anchor': {env_id: ob.get('anchor')}})\n"
     "            b = collate_fn([row])\n"
     "            p_ids, p_mask, p_pos = b['input_ids'], b['attention_mask'], b['position_ids']\n"
     "            resp = out.batch['responses']\n"
     "            R = resp.size(1)\n"
     "            assert p_ids.size(1) == out.batch['prompts'].size(1), (p_ids.shape, out.batch['prompts'].shape)\n"
     "            d = torch.arange(1, R + 1, device=p_pos.device).unsqueeze(0)\n"
     "            if p_pos.dim() == 3:\n"
     "                d = d.view(1, 1, -1).expand(1, p_pos.size(1), -1)\n"
     "            dev = out.batch['input_ids'].device\n"
     "            out.batch['prompts'] = p_ids.to(dev, out.batch['prompts'].dtype)\n"
     "            out.batch['input_ids'] = torch.cat([p_ids.to(dev, resp.dtype), resp], dim=-1)\n"
     "            am = out.batch['attention_mask']\n"
     "            out.batch['attention_mask'] = torch.cat([p_mask.to(dev, am.dtype), am[:, -R:]], dim=-1)\n"
     "            pp = out.batch['position_ids']\n"
     "            out.batch['position_ids'] = torch.cat([p_pos, p_pos[..., -1:] + d], dim=-1).to(dev, pp.dtype)\n"
     "            assert out.batch['position_ids'].shape == pp.shape, (out.batch['position_ids'].shape, pp.shape)\n"
     "        return out, hinted\n\n"
     "    def preprocess_batch(\n"),
    ("        pending: dict[int, _Req] = {}\n",
     "        pending: dict[int, _Req] = {}\n"
     f"        _mc_obs = {{}}  # {TAG}: 每个 env 最近一次送去推理的观测（提示词替换用）\n"
     "        _mc_swap = __import__('os').environ.get('MCVLA_PROMPT_SWAP', '') == '1'\n"),
    ("                    pending[env_id] = req\n",
     "                    pending[env_id] = req\n"
     f"                    _mc_obs[env_id] = obs_i  # {TAG}\n"),
    ("                        pending[env_id] = req2\n",
     "                        pending[env_id] = req2\n"
     f"                        _mc_obs[env_id] = next_obs  # {TAG}\n"),
    ("                    batch_list = to_list_of_dict(out)\n",
     f"                    if _mc_swap:  # {TAG}: 带提示的局用不带提示的提示词训练\n"
     "                        out, _hinted = self._mcvla_swap_prompt(out, env_id, _mc_obs.get(env_id), gen_batch)\n"
     "                        out.non_tensor_batch['mc_hinted'] = _to_singleton_field(_hinted)\n"
     "                    batch_list = to_list_of_dict(out)\n"),
])


# 训练器：old_log_prob 之前取出 hint_*（不传给 worker）；之后对带提示的行算 Δ；compute_advantage 之后按 Δ 加权（MCVLA_DELTA_W=1）。
patch("verl/trainer/ppo/ray_trainer.py", [
    ("                    with _timer(\"old_log_prob\", timing_raw):\n",
     f"                    _mc_hint = None  # {TAG}: 带提示的提示词（循环内特权提示）\n"
     "                    if 'hint_input_ids' in batch.batch.keys():\n"
     "                        _mc_hint = batch.pop(batch_keys=['hint_input_ids', 'hint_attention_mask', 'hint_position_ids'])\n"
     "                    with _timer(\"old_log_prob\", timing_raw):\n"),
    ("                        batch = batch.union(old_log_prob)\n",
     "                        batch = batch.union(old_log_prob)\n"
     f"                        if _mc_hint is not None:  # {TAG}: 反事实量 Δ = log π(a|s,h) − log π(a|s)\n"
     "                            from mcvla.rl.advantage import compute_hint_delta\n"
     "                            metrics.update(compute_hint_delta(batch, _mc_hint, self.actor_rollout_wg,\n"
     "                                                              pad_dataproto_to_divisor, unpad_dataproto))\n"
     "                            del _mc_hint\n"),
    ("                    # MCVLA patch: 优势已在全部样本上算好；更新时随机抽取固定行数，各对照组更新量相同\n",
     f"                    if __import__('os').environ.get('MCVLA_DELTA_W', '') == '1':  # {TAG}: 反事实信用加权\n"
     "                        from mcvla.rl.advantage import apply_delta_weights\n"
     "                        metrics.update(apply_delta_weights(batch, float(__import__('os').environ.get('MCVLA_DELTA_WMAX', 5.0))))\n"
     "                    # MCVLA patch: 优势已在全部样本上算好；更新时随机抽取固定行数，各对照组更新量相同\n"),
])


# 多模态 log-prob 按行数切片，支持不足一批及无法整除的提示样本子集。
patch("verl/workers/actor/dp_actor.py", [(
    '            num_micro_batches = data.batch.batch_size[0] // micro_batch_size\n'
    '            non_tensor_select_keys = ["multi_modal_inputs"]\n'
    '            micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)\n',
    '            # MCVLA patch: hinted subsets can have a partial final micro-batch.\n'
    '            selected = data.select(select_keys, ["multi_modal_inputs"])\n'
    '            micro_batches = [selected.slice(start, start + micro_batch_size)\n'
    '                             for start in range(0, len(selected), micro_batch_size)]\n',
)])

print("done")

# MCVLA patch: history images have an explicit 320x180 input size.
patch("agent_system/multi_turn_rollout/utils.py", [(
    "    if (image.width * image.height) < min_pixels:\n",
    "    # MCVLA patch: preserve the memprobe history size; legacy path is unchanged.\n"
    "    import os\n"
    "    if os.environ.get('MCVLA_HISTORY', '') == '1':\n"
    "        min_pixels = 0\n"
    "    if (image.width * image.height) < min_pixels:\n",
)])


# e4 trajectory-normalized token-PPO (opt-in MCVLA_TRAJ_NORM=1).
# Keep old-mode arithmetic unchanged; all new behavior is data/flag gated.
patch("agent_system/multi_turn_rollout/utils.py", [(
    "        dup_proto = data.select_idxs(dup_indices)\n",
    "        dup_proto = data.select_idxs(dup_indices)\n"
    "        if 'mcvla_loss_weight' in dup_proto.batch:  # MCVLA e4: padding is not data\n"
    "            dup_proto.batch['mcvla_loss_weight'] = torch.zeros_like(dup_proto.batch['mcvla_loss_weight'])\n"
    "            dup_proto.batch['mcvla_real_row'] = torch.zeros_like(dup_proto.batch['mcvla_real_row'])\n"
    "            dup_proto.batch['advantages'] = torch.zeros_like(dup_proto.batch['advantages'])\n"
    "            dup_proto.batch['returns'] = torch.zeros_like(dup_proto.batch['returns'])\n",
)])
patch("verl/trainer/ppo/ray_trainer.py", [(
    "                    batch = adjust_batch(self.config, batch)\n",
    "                    from mcvla.rl.trajectory_weighting import enabled as _traj_norm_enabled\n"
    "                    if _traj_norm_enabled():  # MCVLA e4: statistics precede padding\n"
    "                        if self.config.algorithm.adv_estimator != AdvantageEstimator.GROW:\n"
    "                            raise ValueError('MCVLA_TRAJ_NORM only supports GROW')\n"
    "                        from mcvla.rl.trajectory_weighting import prepare_trajectory_batch\n"
    "                        batch.batch['response_mask'] = compute_response_mask(batch)\n"
    "                        metrics.update(prepare_trajectory_batch(batch))\n"
    "                    batch = adjust_batch(self.config, batch)\n",
    "# MCVLA e4: statistics precede padding",
), (
    "    elif adv_estimator == AdvantageEstimator.GROW:  # MCVLA patch\n"
    "        from mcvla.rl.advantage import grow_advantage\n",
    "    elif adv_estimator == AdvantageEstimator.GROW:  # MCVLA patch\n"
    "        if data.meta_info.get('mcvla_traj_norm', False):  # MCVLA e4: already computed on real rows\n"
    "            return data\n"
    "        from mcvla.rl.advantage import grow_advantage\n",
), (
    '                    if _mur and len(batch) > _mur:\n',
    '                    if _traj_norm_enabled():  # MCVLA e4: only real rows can enter uniform sampling\n'
    '                        from mcvla.rl.trajectory_weighting import prepare_actor_sample\n'
    '                        _sample_seed = self.global_steps + int(__import__("os").environ.get("MCVLA_SEGMENT_BASE_ROUND", "0"))\n'
    '                        batch, _sample_stats = prepare_actor_sample(batch, _mur, _sample_seed,\n'
    '                            lambda value: adjust_batch(self.config, value))\n'
    '                        metrics.update(_sample_stats)\n'
    '                    elif _mur and len(batch) > _mur:\n',
)])
patch("verl/trainer/ppo/core_algos.py", [(
    '    loss_agg_mode: str = "token-mean",\n):\n',
    '    loss_agg_mode: str = "token-mean",\n    row_weights=None,  # MCVLA e4\n):\n',
), (
    '    pg_loss = agg_loss(loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)\n',
    '    if row_weights is not None:  # MCVLA e4\n'
    '        from mcvla.rl.trajectory_weighting import aggregate_trajectory_loss\n'
    '        pg_loss = aggregate_trajectory_loss(pg_losses, response_mask, row_weights)\n'
    '    else:\n'
    '        pg_loss = agg_loss(loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)\n',
)])
patch("verl/workers/actor/dp_actor.py", [(
    '        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]\n',
    '        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]\n'
    '        if "mcvla_loss_weight" in data.batch:  # MCVLA e4\n'
    '            select_keys.append("mcvla_loss_weight")\n',
), (
    '                        loss_agg_mode=loss_agg_mode,\n                    )\n',
    '                        loss_agg_mode=loss_agg_mode,\n'
    '                        row_weights=data.get("mcvla_loss_weight"),  # MCVLA e4\n'
    '                    )\n',
), (
    '                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)\n',
    '                        if "mcvla_loss_weight" in data:  # MCVLA e4\n'
    '                            from mcvla.rl.trajectory_weighting import aggregate_trajectory_loss\n'
    '                            entropy_loss = aggregate_trajectory_loss(entropy, response_mask, data["mcvla_loss_weight"])\n'
    '                        else:\n'
    '                            entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)\n',
), (
    '                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)\n',
    '                        if "mcvla_loss_weight" in data:  # MCVLA e4\n'
    '                            from mcvla.rl.trajectory_weighting import aggregate_trajectory_loss\n'
    '                            kl_loss = aggregate_trajectory_loss(kld, response_mask, data["mcvla_loss_weight"])\n'
    '                        else:\n'
    '                            kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)\n',
)])

# e4 gradient accumulation uses the actual physical row count, including when
# token-based dynamic microbatches have different numbers of action rows.
patch("verl/workers/actor/dp_actor.py", [(
    '                    if self.config.use_dynamic_bsz:\n'
    '                        # relative to the dynamic bsz\n',
    '                    if "mcvla_loss_weight" in data:  # MCVLA e4: row-count accumulation\n'
    '                        loss = policy_loss * (responses.size(0) / self.config.ppo_mini_batch_size)\n'
    '                    elif self.config.use_dynamic_bsz:\n'
    '                        # relative to the dynamic bsz\n',
)])

# EC integrity: a rollout with infrastructure/inference errors is never an RL failure.
# Opt-in to preserve legacy behavior; abort before success/reward/advantage/update.
patch("agent_system/multi_turn_rollout/inference_batcher.py", [(
    "        self._stop = False\n",
    "        self._stop = False\n"
    "        self._mcvla_error = None  # MCVLA strict rollout: visible to collector\n",
), (
    "        except Exception as e:\n            breakpoint()\n",
    "        except Exception as e:\n"
    "            if __import__('os').environ.get('MCVLA_STRICT_EPISODE_BUDGET', '') == '1':\n"
    "                self._mcvla_error = e  # MCVLA strict rollout: do not strand requests\n"
    "                for req in locals().get('batch_reqs', []):\n"
    "                    req.result = None\n"
    "                    req.done_event.set()\n"
    "                return\n"
    "            breakpoint()\n",
    "# MCVLA strict rollout: do not strand requests",
)])
patch("agent_system/multi_turn_rollout/rollout_loop.py", [(
    "        # ========= 主循环 =========\n        while True:\n            any_event = False\n",
    "        # MCVLA strict rollout: infrastructure failures must not become training labels.\n"
    "        _mc_strict = __import__('os').environ.get('MCVLA_STRICT_EPISODE_BUDGET', '') == '1'\n"
    "        def _mc_abort(stage, env_id, cause):\n"
    "            for batcher in batchers:\n"
    "                batcher.stop()\n"
    "            executor.shutdown(wait=False, cancel_futures=True)\n"
    "            step_executor.shutdown(wait=False, cancel_futures=True)\n"
    "            raise RuntimeError(f'MCVLA strict rollout aborted before reward/update: stage={stage}, env_id={env_id}, cause={cause!r}') from cause\n"
    "        def _mc_check_info(info, stage, env_id):\n"
    "            if _mc_strict and isinstance(info, dict) and 'error' in info:\n"
    "                _mc_abort(stage, env_id, RuntimeError(f'Environment error metadata: {info[\"error\"]!r}'))\n"
    "        # ========= 主循环 =========\n"
    "        while True:\n"
    "            any_event = False\n"
    "            if _mc_strict:\n"
    "                for batcher in batchers:\n"
    "                    if getattr(batcher, '_mcvla_error', None) is not None:\n"
    "                        _mc_abort('inference_batcher', None, batcher._mcvla_error)\n",
    "# MCVLA strict rollout: infrastructure failures must not become training labels.",
), (
    "                    except Exception:\n                        print(f\"Exception during env {env_id} reset; retrying...\")\n",
    "                    except Exception as e:\n"
    "                        if _mc_strict:  # MCVLA strict rollout: no hidden reset retry\n"
    "                            _mc_abort('reset', env_id, e)\n"
    "                        print(f\"Exception during env {env_id} reset; retrying...\")\n",
), (
    "                    # 提交到 batcher：附加 meta（对齐同步版）\n",
    "                    _mc_check_info(info_i, 'reset_info', env_id)  # MCVLA strict rollout\n"
    "                    # 提交到 batcher：附加 meta（对齐同步版）\n",
    "_mc_check_info(info_i, 'reset_info', env_id)",
), (
    "                except Exception as e:\n                    import traceback\n                    traceback.print_exc()\n                    is_done[env_id] = True\n                    total_infos[env_id].append({\"error\": str(e), \"stage\": \"inference\"})\n",
    "                except Exception as e:\n"
    "                    if _mc_strict:  # MCVLA strict rollout\n"
    "                        _mc_abort('inference', env_id, e)\n"
    "                    import traceback\n"
    "                    traceback.print_exc()\n"
    "                    is_done[env_id] = True\n"
    "                    total_infos[env_id].append({\"error\": str(e), \"stage\": \"inference\"})\n",
), (
    "                        traceback.print_exc()\n                        breakpoint()        \n",
    "                        traceback.print_exc()\n"
    "                        if _mc_strict:  # MCVLA strict rollout\n"
    "                            raise\n"
    "                        breakpoint()        \n",
), (
    "                    next_obs, reward, done, info = _fut.result()  # MCVLA patch: 已在线程池中执行\n",
    "                    next_obs, reward, done, info = _fut.result()  # MCVLA patch: 已在线程池中执行\n"
    "                    _mc_check_info(info, 'step_info', env_id)  # MCVLA strict rollout\n",
), (
    "                except Exception as e:\n                    import traceback\n                    traceback.print_exc()\n                    is_done[env_id] = True\n                    total_infos[env_id].append({\"error\": str(e), \"stage\": \"inference/step\"})\n",
    "                except Exception as e:\n"
    "                    if _mc_strict:  # MCVLA strict rollout\n"
    "                        _mc_abort('inference/step', env_id, e)\n"
    "                    import traceback\n"
    "                    traceback.print_exc()\n"
    "                    is_done[env_id] = True\n"
    "                    total_infos[env_id].append({\"error\": str(e), \"stage\": \"inference/step\"})\n",
), (
    "                is_done[:] = True\n                print(\"Rollout breaked due to env finished ratio.\")\n",
    "                if _mc_strict and (not is_done.all() or pending or reset_futures or step_futures):  # MCVLA strict rollout: incomplete trajectories are not failures\n"
    "                    _mc_abort('unfinished_rollout', None, RuntimeError(f'Premature finished-ratio exit; unfinished={np.flatnonzero(~is_done).tolist()}'))\n"
    "                is_done[:] = True\n"
    "                print(\"Rollout breaked due to env finished ratio.\")\n",
)])

# Repair the initial strict guard if an earlier local patch was already applied.
patch("agent_system/multi_turn_rollout/rollout_loop.py", [(
    "                if _mc_strict:  # MCVLA strict rollout: incomplete trajectories are not failures\n",
    "                if _mc_strict and (not is_done.all() or pending or reset_futures or step_futures):  # MCVLA strict rollout: incomplete trajectories are not failures\n",
), (
    "                if len(resp.shape) > 1 and resp.shape[0] > 1:\n                    breakpoint()\n",
    "                if len(resp.shape) > 1 and resp.shape[0] > 1:\n"
    "                    if _mc_strict:  # MCVLA strict rollout: malformed decode must not enter debugger\n"
    "                        raise ValueError(f'Expected one response row, got {resp.shape}')\n"
    "                    breakpoint()\n",
)])

# EC section 7: only classified environment faults are recoverable. Inference,
# decoding and unclassified Python exceptions remain fatal in either strict mode.
patch("agent_system/multi_turn_rollout/inference_batcher.py", [(
    "            if __import__('os').environ.get('MCVLA_STRICT_EPISODE_BUDGET', '') == '1':\n",
    "            if (__import__('os').environ.get('MCVLA_STRICT_EPISODE_BUDGET', '') == '1'\n"
    "                    or __import__('os').environ.get('MCVLA_INFRA_POLICY') == 'exclude_group'):  # MCVLA EC7\n",
)])
patch("agent_system/multi_turn_rollout/rollout_loop.py", [(
    "        _mc_strict = __import__('os').environ.get('MCVLA_STRICT_EPISODE_BUDGET', '') == '1'\n",
    "        _mc_strict = __import__('os').environ.get('MCVLA_STRICT_EPISODE_BUDGET', '') == '1'\n"
    "        _mc_exclude_group = __import__('os').environ.get('MCVLA_INFRA_POLICY') == 'exclude_group'  # MCVLA EC7\n"
    "        _mc_strict = _mc_strict or _mc_exclude_group\n"
    "        _mc_eval = not bool(getattr(getattr(envs, 'envs', None), 'is_train', True))\n"
    "        _mc_retries = np.zeros(batch_size, dtype=np.int32)\n",
), (
    "        def _mc_check_info(info, stage, env_id):\n",
    "        def _mc_check_info(info, stage, env_id):\n"
    "            if _mc_exclude_group and isinstance(info, dict) and info.get('infra_error', False):\n"
    "                return  # MCVLA EC7: manager already rebuilt the failed process\n",
), (
    "        # ========= 主循环 =========\n        while True:\n",
    "        def _mc_retry_eval(info, env_id):  # MCVLA EC7: a retry is a new complete trajectory\n"
    "            nonlocal total_batch_list_flat_num, breakflagtime\n"
    "            if not (_mc_exclude_group and _mc_eval and isinstance(info, dict)\n"
    "                    and info.get('infra_error', False) and _mc_retries[env_id] == 0):\n"
    "                return False\n"
    "            _mc_retries[env_id] += 1\n"
    "            total_batch_list[env_id].clear()\n"
    "            total_infos[env_id].clear()\n"
    "            episode_rewards[env_id] = 0\n"
    "            episode_lengths[env_id] = 0\n"
    "            is_done[env_id] = False\n"
    "            _mc_obs.pop(env_id, None)\n"
    "            traj_uid[env_id] = str(uuid.uuid4())\n"
    "            total_batch_list_flat_num = sum(len(rows) for rows in total_batch_list)\n"
    "            breakflagtime = time.time()\n"
    "            reset_futures[env_id] = executor.submit(envs.retry_episode, env_id)\n"
    "            return True\n"
    "        # ========= 主循环 =========\n        while True:\n",
), (
    "                    _mc_check_info(info_i, 'reset_info', env_id)  # MCVLA strict rollout\n",
    "                    _mc_check_info(info_i, 'reset_info', env_id)  # MCVLA strict rollout\n"
    "                    if _mc_exclude_group and isinstance(info_i, dict) and info_i.get('infra_error', False):\n"
    "                        any_event = True\n"
    "                        if _mc_retry_eval(info_i, env_id):\n"
    "                            continue\n"
    "                        total_infos[env_id].append(info_i)\n"
    "                        is_done[env_id] = True\n"
    "                        finished_resets.append(env_id)\n"
    "                        continue  # MCVLA EC7: never infer from a reset-error placeholder\n",
), (
    "                    _mc_check_info(info, 'step_info', env_id)  # MCVLA strict rollout\n",
    "                    _mc_check_info(info, 'step_info', env_id)  # MCVLA strict rollout\n"
    "                    if _mc_retry_eval(info, env_id):\n"
    "                        any_event = True\n"
    "                        continue\n",
), (
    '            if (time.time() - breakflagtime)*finished_ratio > getattr(self.config.env, "rollout_done_wait", 20) and breakflagtime > 0 and finished_ratio > 0.5:\n',
    '            if not _mc_exclude_group and (time.time() - breakflagtime)*finished_ratio > getattr(self.config.env, "rollout_done_wait", 20) and breakflagtime > 0 and finished_ratio > 0.5:  # MCVLA EC7: finite worker timeouts finish every slot\n',
)])

# Gather preserves raw slot/row identities while reporting episode means only on
# surviving groups. Empty reset-fault trajectories are accounted for by env IDs.
patch("agent_system/multi_turn_rollout/rollout_loop.py", [(
    "            success: Dict[str, np.ndarray],\n            traj_uid: np.ndarray,\n            ) -> DataProto:\n",
    "            success: Dict[str, np.ndarray],\n            traj_uid: np.ndarray,\n            excluded_env_ids=None,  # MCVLA EC7\n            ) -> DataProto:\n",
), (
    "        episode_rewards_mean = np.mean(episode_rewards)\n",
    "        _mc_stat_rewards, _mc_stat_lengths = episode_rewards, episode_lengths\n"
    "        if excluded_env_ids:  # MCVLA EC7: a whole invalid group has no outcome label\n"
    "            _mc_keep = np.asarray([i for i in range(batch_size) if i not in excluded_env_ids], dtype=np.int64)\n"
    "            _mc_stat_rewards, _mc_stat_lengths = episode_rewards[_mc_keep], episode_lengths[_mc_keep]\n"
    "        episode_rewards_mean = np.mean(_mc_stat_rewards)\n",
), (
    "        episode_rewards_min = np.min(episode_rewards)\n        episode_rewards_max = np.max(episode_rewards)\n\n"
    "        episode_lengths_mean = np.mean(episode_lengths)\n        episode_lengths_min = np.min(episode_lengths)\n        episode_lengths_max = np.max(episode_lengths)\n",
    "        episode_rewards_min = np.min(_mc_stat_rewards) if len(_mc_stat_rewards) else np.nan\n"
    "        episode_rewards_max = np.max(_mc_stat_rewards) if len(_mc_stat_rewards) else np.nan\n\n"
    "        episode_lengths_mean = np.mean(_mc_stat_lengths)\n"
    "        episode_lengths_min = np.min(_mc_stat_lengths) if len(_mc_stat_lengths) else np.nan\n"
    "        episode_lengths_max = np.max(_mc_stat_lengths) if len(_mc_stat_lengths) else np.nan\n",
), (
    "            success=total_success,\n            traj_uid=total_traj_uid,\n        )\n",
    "            success=total_success,\n            traj_uid=total_traj_uid,\n"
    "            excluded_env_ids=getattr(envs, '_mcvla_infra_excluded_env_ids', set()),  # MCVLA EC7\n"
    "        )\n",
), (
    "        gen_batch_output.meta_info['step_level_batch_size'] = gen_batch_output.batch['input_ids'].shape[0]\n",
    "        gen_batch_output.meta_info['step_level_batch_size'] = gen_batch_output.batch['input_ids'].shape[0]\n"
    "        if __import__('os').environ.get('MCVLA_INFRA_POLICY') == 'exclude_group':  # MCVLA EC7\n"
    "            _mc_excluded = getattr(envs, '_mcvla_infra_excluded_env_ids', set())\n"
    "            gen_batch_output.meta_info['mcvla_valid_trajectories'] = len(total_batch_list) - len(_mc_excluded)\n"
    "            gen_batch_output.meta_info['mcvla_infra_stats'] = dict(getattr(envs, '_mcvla_infra_stats', {}))\n"
    "            _mc_valid_lengths = [v for i, v in enumerate(total_episode_lengths) if i not in _mc_excluded]\n"
    "            gen_batch_output.meta_info['avg_length'] = np.mean(_mc_valid_lengths)\n"
    "            if not is_train:\n"
    "                from mcvla.rl.trajectory_weighting import discard_infra_rows\n"
    "                gen_batch_output = discard_infra_rows(gen_batch_output)\n",
)])

# Mask/advantage preparation happens before distributed padding. Drop the zeroed
# infrastructure rows before *all* reward/logprob/entropy/KL statistics and the
# existing MAX_UPDATE_ROWS selection; no-fault batches return the same object.
patch("verl/trainer/ppo/ray_trainer.py", [(
    "                        metrics.update(prepare_trajectory_batch(batch))\n",
    "                        metrics.update(prepare_trajectory_batch(batch))\n"
    "                        metrics.update(batch.meta_info.get('mcvla_infra_stats', {}))\n"
    "                        from mcvla.rl.trajectory_weighting import discard_infra_rows\n"
    "                        batch = discard_infra_rows(batch)  # MCVLA EC7\n"
    "                        metrics['mcvla/infra_valid_rows'] = len(batch)\n"
    "                        metrics['mcvla/infra_excluded_rows'] = batch.meta_info.get('mcvla_infra_excluded_rows', 0)\n",
)])
