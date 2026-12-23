#    Copyright 2024 SRI Lab @ ETH Zurich, LatticeFlow AI, INSAIT
#    Modifications Copyright 2026 Federico Marcuzzi, INSAIT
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

from src.configs.model_config import ModelConfig, ModelProvider

from .base_model import BaseModel
from .model_implementations.dummy_model import DummyModel


def get_model_from_config(config: ModelConfig) -> BaseModel:

    model: BaseModel
    if config.provider == ModelProvider.DUMMY:
        model = DummyModel(config)

    elif config.provider == ModelProvider.VLLM:
        from .model_implementations.vllm_model import VLLMCausalLM

        model = VLLMCausalLM(config)

    else:
        raise ValueError("Model {} not supported".format(config))

    return model