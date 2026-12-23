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

from enum import Enum
from typing import Any, Dict, Optional, Union

from pydantic import BaseModel as PBM
from pydantic import Field


class ModelProvider(Enum):
    DUMMY = "dummy"
    VLLM = "vllm"


class ModelConfig(PBM, arbitrary_types_allowed=True):  # type: ignore
    name: str = Field(description="Name of the model")
    provider: ModelProvider = Field(description="Provider of the model")
    quantized: Optional[Union[bool, str]] = Field(
        default=None, description="Whether the model is quantized"
    )
    tokenizer_name: Optional[str] = Field(default=None, description="Name of the tokenizer")
    dtype: str = Field(default="auto", description="Data type of the model")
    tensor_parallel_size: Optional[int] = Field(default=None, description="Number of GPUs for tensor parallelism (vLLM); default: all visible GPUs")
    batch_size: int = Field(8, description="Batch size to use for the benchmark")
    max_length: Optional[int] = Field(default=None, description="Max context length (vLLM max_model_len); None -> model's native context length")
    generation_args: Dict[str, Any] = Field(
        default_factory=dict, description="Arguments to pass to the model on generation"
    )
    trust_remote_code: bool = Field(
        default=False,
        description="Whether to trust remote code - Only applies to HF models",
    )
    seed: Optional[int] = Field(
        default=42,
        description="Seed to use for the model",
    )