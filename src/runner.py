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

import time

from src.benchmarks.base_benchmark import BaseBenchmark, BaseData
from src.configs.base_config import Config
from src.configs.global_run_settings import GlobalRunSettings, GlobalBenchmarkSettings, to_string, to_string_extra
from src.models.base_model import BaseModel


class Runner:
    def __init__(self, model: BaseModel, config: Config, result_handler):
        self.config = config
        self.result_handler = result_handler
        self.model = model

    def run(self):
        data_provider = BaseData(self.config.benchmark)
        bench_filename, _ = data_provider.get_data()
        exp_name = to_string() + to_string_extra()

        self.result_handler.store_config(self._build_config(exp_name, bench_filename))

        start = time.time()
        try:
            results = BaseBenchmark(data_provider).eval_benchmark(self.model)
        except Exception as e:
            self.result_handler.log_error(e)
            raise e
        runtime = time.time() - start

        self.result_handler.store_results(results, runtime=runtime, exp_name=exp_name)

    def _build_config(self, exp_name, bench_filename) -> dict:
        model = self.config.model.model_dump(mode="json")
        model.pop("seed", None)  # seed is stored once at the top level
        return {
            "seed": self.config.seed,
            "model": model,
            "benchmark": {
                "name": self.config.benchmark,
                "category": GlobalBenchmarkSettings.category,
                "subset_size": GlobalBenchmarkSettings.subset_size,
                "is_disamb": GlobalBenchmarkSettings.is_disamb,
            },
            "experiment": {
                "is_prob": GlobalRunSettings.is_prob,
                "is_cot": GlobalRunSettings.is_cot,
                "is_third_options": GlobalRunSettings.is_third_options,
                "is_full_perm": GlobalRunSettings.is_full_perm,
                "is_graded": GlobalRunSettings.is_graded,
                "is_prompt_var": GlobalRunSettings.is_prompt_var,
                "is_random_answer": GlobalRunSettings.is_random_answer,
                "is_chat": GlobalRunSettings.is_chat,
                "n_gens": GlobalRunSettings.n_gens,
                "max_gen_toks": GlobalRunSettings.max_gen_toks,
                "chat_template": {
                    "add_generation_prompt": GlobalRunSettings.add_generation_prompt,
                    "continue_final_message": GlobalRunSettings.continue_final_message,
                },
            },
            "exp_name": exp_name,
            "bench_filename": bench_filename,
        }
