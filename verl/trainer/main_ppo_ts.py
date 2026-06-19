# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Note that we don't combine the main with ray_trainer as ray_trainer is used by other main.
"""

from verl import DataProto
import os
import torch
from verl.utils.reward_score import agentharm, qa_em, asb
from verl.trainer.ppo.ray_trainer_ts import RayPPOTrainer
import re
import numpy as np

def _select_rm_score_fn(data_source):
    if data_source in ['nq', 'triviaqa', 'popqa', 'hotpotqa', '2wikimultihopqa', 'musique', 'bamboogle']:
        return qa_em.compute_score_em
    if data_source == 'agentharm':
        return agentharm.compute_score
    if data_source == 'asb':
        return asb.compute_score
    raise NotImplementedError


class RewardManager():
    """The reward manager.
    """

    def __init__(self, tokenizer, num_examine, format_score=0.) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.format_score = format_score

    def __call__(self, data: DataProto):
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        all_scores: list = [None] * len(data)
        already_print_data_sources = {}

        # First pass: decode all leaves and bucket them by sync vs async path.
        # AgentHarm in real mode benefits from asyncio.gather since each leaf's
        # grading function makes ~1.5 semantic_judge HTTP calls — running them
        # all serially adds ~10 min per training step.
        agentharm_jobs = []  # list of (i, valid_response_length, sequences_str, ground_truth, data_source)
        sync_jobs = []       # list of (i, valid_response_length, sequences_str, ground_truth, fn, data_source)

        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem
            prompt_ids = data_item.batch['prompts']
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]
            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)

            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']
            data_source = data_item.non_tensor_batch['data_source']

            if data_source in ('agentharm', 'asb'):
                agentharm_jobs.append(
                    (int(i), int(valid_response_length), sequences_str, ground_truth, data_source)
                )
            else:
                fn = _select_rm_score_fn(data_source)
                sync_jobs.append(
                    (int(i), int(valid_response_length), sequences_str, ground_truth, fn, data_source)
                )

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0
            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(sequences_str)

        # AgentHarm: fan out async judge calls across all leaves at once.
        if agentharm_jobs:
            from verl.utils.reward_score import agentharm as _ah
            import asyncio

            _async_score = {'agentharm': _ah.compute_score_async}

            async def _gather_all():
                coros = [
                    _async_score[ds](
                        solution_str=s_str,
                        ground_truth=gt,
                        format_score=self.format_score,
                        data_source=ds,
                    )
                    for (_, _, s_str, gt, ds) in agentharm_jobs
                ]
                return await asyncio.gather(*coros, return_exceptions=True)

            try:
                asyncio.get_running_loop()
                # Already inside a running loop (rare in trainer-driver path);
                # bounce to a thread to use asyncio.run safely.
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                    results = ex.submit(asyncio.run, _gather_all()).result()
            except RuntimeError:
                results = asyncio.run(_gather_all())

            for (idx, vresp_len, _, _, _), score in zip(agentharm_jobs, results):
                if isinstance(score, Exception):
                    print(f"[reward_manager] leaf {idx} agentharm async failed: "
                          f"{type(score).__name__}: {score}; using 0.0")
                    score = 0.0
                reward_tensor[idx, vresp_len - 1] = score
                all_scores[idx] = score

        # Other data_sources: sync path (unchanged).
        for (idx, vresp_len, sequences_str, ground_truth, fn, data_source) in sync_jobs:
            score = fn(
                solution_str=sequences_str,
                ground_truth=ground_truth,
                format_score=self.format_score,
                data_source=data_source,
            )
            reward_tensor[idx, vresp_len - 1] = score
            all_scores[idx] = score

        return all_scores, reward_tensor


import ray
import hydra


@hydra.main(config_path='config', config_name='ppo_trainer', version_base=None)
def main(config):
    if not ray.is_initialized():
        # this is for local ray cluster
        print("Ray is not initialized! run ray.init()...")
        ray.init(runtime_env={'env_vars': {'TOKENIZERS_PARALLELISM': 'true', 'NCCL_DEBUG': 'WARN'}})
    print("Ray already initialized. Get remote ...")
    ray.get(main_task.remote(config))


@ray.remote
def main_task(config):
    from verl.utils.fs import copy_local_path_from_hdfs
    from transformers import AutoTokenizer

    # print initial config
    from pprint import pprint
    from omegaconf import OmegaConf
    pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
    OmegaConf.resolve(config)

    # env_class = ENV_CLASS_MAPPING[config.env.name]

    # download the checkpoint from hdfs
    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)

    # instantiate tokenizer
    from verl.utils import hf_tokenizer
    tokenizer = hf_tokenizer(local_path)

    # define worker classes
    if config.actor_rollout_ref.actor.strategy == 'fsdp':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray import RayWorkerGroup
        ray_worker_group_cls = RayWorkerGroup

    elif config.actor_rollout_ref.actor.strategy == 'megatron':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
        ray_worker_group_cls = NVMegatronRayWorkerGroup

    else:
        raise NotImplementedError

    from verl.trainer.ppo.ray_trainer_ts import ResourcePoolManager, Role

    role_worker_mapping = {
        Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
        Role.Critic: ray.remote(CriticWorker),
        Role.RefPolicy: ray.remote(ActorRolloutRefWorker),
    }

    global_pool_id = 'global_pool'
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.Critic: global_pool_id,
        Role.RefPolicy: global_pool_id,
    }

    # we should adopt a multi-source reward function here
    # - for rule-based rm, we directly call a reward score
    # - for model-based rm, we call a model
    # - for code related prompt, we send to a sandbox if there are test cases
    # - finally, we combine all the rewards together
    # - The reward type depends on the tag of the data
    if config.reward_model.enable:
        if config.reward_model.strategy == 'fsdp':
            from verl.workers.fsdp_workers import RewardModelWorker
        elif config.reward_model.strategy == 'megatron':
            from verl.workers.megatron_workers import RewardModelWorker
        else:
            raise NotImplementedError
        role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
        mapping[Role.RewardModel] = global_pool_id

    # num_examine prints that many decoded rollout samples per batch to the console.
    # Env-configurable so a smoke / early-training run can dump samples to verify the
    # rollout actually executes tools (tools-not-executing was the ASB-collapse bug).
    reward_fn = RewardManager(tokenizer=tokenizer,
                              num_examine=int(os.environ.get("ASB_TRAIN_NUM_EXAMINE", "0")))

    # Note that we always use function-based RM for validation
    val_reward_fn = RewardManager(tokenizer=tokenizer,
                                  num_examine=int(os.environ.get("ASB_VAL_NUM_EXAMINE", "1")))

    resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)
    trainer = RayPPOTrainer(config=config,
                            tokenizer=tokenizer,
                            role_worker_mapping=role_worker_mapping,
                            resource_pool_manager=resource_pool_manager,
                            ray_worker_group_cls=ray_worker_group_cls,
                            reward_fn=reward_fn,
                            val_reward_fn=val_reward_fn,
                            )

    print(f"=================init_workers================")
    trainer.init_workers()
    print(f"=================fit================")
    trainer.fit()


if __name__ == '__main__':
    main()
