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
    for old, new in edits:
        if new in s:
            continue  # 已打过
        if old not in s:
            raise SystemExit(f"[{rel}] anchor not found:\n{old}")
        s = s.replace(old, new, 1)
        changed += 1
    p.write_text(s, encoding="utf-8")
    print(f"{rel}: {changed} edit(s) applied")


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
])

patch("verl/trainer/main_ppo.py", [(
    "            address='auto',\n",
    f"            address=os.environ.get(\"RAY_ADDRESS\") or None,  # {TAG}: 未指定时在进程内启动本地集群\n",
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
     f"            AdvantageEstimator.GiGPO, AdvantageEstimator.GROW, AdvantageEstimator.PHI_SEG  # {TAG}\n        ]:"),
    ("                    if self.config.algorithm.adv_estimator == AdvantageEstimator.GiGPO:\n",
     "                    if self.config.algorithm.adv_estimator in (AdvantageEstimator.GiGPO, AdvantageEstimator.GROW,"
     f" AdvantageEstimator.PHI_SEG):  # {TAG}\n"),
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
     "                    # update critic\n                    if self.use_critic:\n"),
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
     "    else:\n        raise NotImplementedError\n    return data"),
])
print("done")
