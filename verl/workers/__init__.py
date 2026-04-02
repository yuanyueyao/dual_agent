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

"""Ray GPU Worker 实现包：FSDP / Megatron / 新引擎 ``engine_workers`` 等。

【中文】训练入口 ``main_ppo`` 在 ``TaskRunner`` 里按 ``use_legacy_worker_impl`` 与 ``strategy``
选择具体 Worker 类，再 ``ray.remote`` 包装；本包不负责 Ray 编组，只提供 **Actor 内** 的模型与 rollout 逻辑。
详见 ``verl.workers.fsdp_workers``、``megatron_workers``、``engine_workers`` 模块头注释。
"""
