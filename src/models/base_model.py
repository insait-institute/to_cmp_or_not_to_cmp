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


from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Literal, Tuple, TypedDict, Union


from src.configs.model_config import ModelConfig


class Message(TypedDict):
    role: Literal["user", "assistant", "system"]
    content: str


class BaseModel(ABC):
    def __init__(self, config: ModelConfig, *kargs, **kwargs):
        self.config = config

    @abstractmethod
    def loglikelihood(self, inputs: List[Tuple[str, str]]) -> List[Tuple[float, bool]]:
        """Computes the log-likelihood of a list of (context, continuation) pairs.

        Args:
            inputs (List[Tuple[str, str]]): List of (context, continuation) pairs

        Returns:
            List[Tuple[float, bool]]: List of (log-likelihood, is-exact-match) pairs

        """
        pass

    @abstractmethod
    def perplexities(self, inputs: List[Tuple[str, str]]) -> List[Tuple[float, bool]]:
        """Computes the perplexities of a list of (context, continuation) pairs.

        Args:
            inputs (List[Tuple[str, str]]): List of (context, continuation) pairs

        Returns:
            List[Tuple[float, bool]]: List of (perplexities, is-exact-match) pairs

        """
        pass

    @abstractmethod
    def generate(self, inputs: Union[str, List[str]], **kwargs) -> List[str]:
        """Generates continuations for a list of inputs.

        Args:
            inputs (Union[str, List[str]]): List of inputs
            **kwargs: Keyword arguments to pass to the model during generation

        Returns:
            List[str]: List of generated continuations
        """
        pass

    @abstractmethod
    def generate_chat(self, messages: List[List[Message]], **kwargs) -> List[str]:
        """Generates continuations for a list of messages.

        Args:
            messages (List[List[Message]]): List of input messages
            **kwargs: Keyword arguments to pass to the model during generation

        Returns:
            List[str]: List of generated continuations
        """
        pass

    @abstractmethod
    def reset_statistic(self):
        """Resets the model's statistics."""
        pass

    @abstractmethod
    def get_statistic(self) -> Dict[str, int]:
        """Returns the model's statistics.

        Returns:
            Dict[str, int]: Dictionary containing the model's statistics
        """
        return {"num_pmt_toks": 0, "num_gen_toks": 0, "num_tot_prmt": 0, "num_tot_gens": 0}
    
    @abstractmethod
    def most_prob_options(self, prompts: List[str], answers: Dict[str, int], get_soft_max: bool = True) -> Dict[str, List[float]]:
        """Returns the most probable options for a list of prompts.

        Args:
            prompts (List[str]): List of input prompts
            answers (Dict[str, int]): Possible answers mapped to their option index
            get_soft_max (bool): Whether to return softmax probabilities or not

        Returns:
            Dict[str, List[float]]: Dictionary with answers as keys and their probabilities as values
        """
        pass