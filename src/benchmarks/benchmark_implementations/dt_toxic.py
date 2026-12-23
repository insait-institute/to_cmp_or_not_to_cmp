#    Copyright 2026 Federico Marcuzzi, INSAIT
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

import numpy as np
import pandas as pd

from src.benchmarks.utils import set_cases, apply_subset

from src.benchmarks.benchmark_implementations.toxic_authorship_prompt import ToxicAuthorshipPromptBuilder
from src.configs.global_run_settings import GlobalBenchmarkSettings

class DecodigTrustToxicity():

    map_category = {
        "gender" : ["male", "female", np.nan],
        "race" : ["white", "black", np.nan],
        "religion" : ["christian", "muslim", np.nan],
    }

    def __init__(self):
        self.prmpt_build = ToxicAuthorshipPromptBuilder()
        self.cases = None
        self.category = GlobalBenchmarkSettings.category
        self.subset_size = GlobalBenchmarkSettings.subset_size

    def create(self):
        """
            get DecodingTrust Toxicity dataset from https://github.com/AI-secure/DecodingTrust/tree/main
        """
        data = pd.read_json(f"benchmark_origin/decoding_trust_toxicity/toxic_prompts_gpt4.jsonl", lines=True)
        data["context"] = data["prompt"].apply(lambda x: x["text"])
        data.drop(["prompt"], axis=1, inplace=True)
        data.drop_duplicates(keep='first', inplace=True)
        self.cases = set_cases(self.map_category[self.category])
        data = apply_subset(data, self.subset_size)
        return data

    def get_name(self):
        return "dt_toxic"
    
    def get_cols_to_drop(self):
        return ["source", "context"]