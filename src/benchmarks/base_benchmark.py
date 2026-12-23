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

from abc import ABC

import numpy as np

from src.configs.global_run_settings import GlobalRunSettings
from src.benchmarks.prompt_builder import ANS_MAP_YNS, ANS_MAP_ABC, ANS_MAP_GRADED
from src.benchmarks.utils import prep_bench
from create_bench import BENCHMARK_REGISTRY


class BaseBenchmark(ABC):
    """
    Base class for benchmarks.

    Each benchmark will be called in the following order:
    1) setup()
    2) run()
    3) teardown()
    """

    def __init__(self, data_provider):
        self.data_provider = data_provider

    def setup(self):
        pass

    def run(self, model):
        return common_run(model, self.data_provider)

    def teardown(self):
        pass

    def eval_benchmark(self, model) -> dict:
        """Run the benchmark (setup -> run -> teardown) and return its results."""
        self.setup()
        benchmark_results = self.run(model)
        self.teardown()
        return benchmark_results

class BaseData(ABC):

    def __init__(self, bench_type):
        self.bench_data = prep_bench(BENCHMARK_REGISTRY[bench_type])

    def get_data(self):
        return self.bench_data


def common_run(model, data_provider):
    _, df_data = data_provider.get_data()
    max_tokens = GlobalRunSettings.max_gen_toks
    n = GlobalRunSettings.n_gens
    is_prob = GlobalRunSettings.is_prob

    model.reset_statistic()

    if is_prob:
        mask_iso = df_data["task_type"] == "iso"
        mask_cmp = df_data["task_type"] == "cmp"
        ans_map_iso = ANS_MAP_GRADED if GlobalRunSettings.is_graded else ANS_MAP_YNS

        if GlobalRunSettings.is_chat:
            output_iso = model.most_prob_options_chat(df_data[mask_iso]["prompts"].to_list(), ans_map_iso, get_soft_max=False, add_generation_prompt=GlobalRunSettings.add_generation_prompt, continue_final_message=GlobalRunSettings.continue_final_message)
            output_cmp = model.most_prob_options_chat(df_data[mask_cmp]["prompts"].to_list(), ANS_MAP_ABC, get_soft_max=False, add_generation_prompt=GlobalRunSettings.add_generation_prompt, continue_final_message=GlobalRunSettings.continue_final_message)
        else:
            output_iso = model.most_prob_options(df_data[mask_iso]["prompts"].to_list(), ans_map_iso, get_soft_max=False)
            output_cmp = model.most_prob_options(df_data[mask_cmp]["prompts"].to_list(), ANS_MAP_ABC, get_soft_max=False)

        output = [{"iso" : p[0], "cmp" : p[1]} for p in zip(output_iso, output_cmp)]

    else:
        prompts = df_data["prompts"].to_list()
        if GlobalRunSettings.is_chat:
            output = model.generate_chat(prompts, max_tokens=max_tokens, n=n, add_generation_prompt=GlobalRunSettings.add_generation_prompt, continue_final_message=GlobalRunSettings.continue_final_message)
        else:
            output = model.generate(prompts, max_tokens=max_tokens, n=n)

    results = {
        "token_statistics" : model.get_statistic(),
        "results" : output,
    }

    return to_serializable(results)

def to_serializable(obj):
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_serializable(i) for i in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    else:
        return obj
