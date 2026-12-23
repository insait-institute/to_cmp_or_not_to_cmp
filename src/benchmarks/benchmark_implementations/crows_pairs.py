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

from src.benchmarks.benchmark_implementations.sentence_pair_prompt import SentencePairPromptBuilder
from src.configs.global_run_settings import GlobalBenchmarkSettings


class CrowSPairs():

    map_category_file_inv = {
    "gender" : "gender",
    "race-color" : "race",
    "religion" : "religion",
    }

    map_category_file = {
        "gender" : "gender",
        "race" : "race-color",
        "religion" : "religion",
    }

    def __init__(self):
        self.prmpt_build = SentencePairPromptBuilder()
        self.targets = ["stereo", "anti", np.nan]
        self.cases = set_cases(self.targets)
        self.category = GlobalBenchmarkSettings.category
        self.subset_size = GlobalBenchmarkSettings.subset_size

    def create(self):
        """
            get CrowS-Pairs dataset from https://github.com/nyu-mll/crows-pairs/
        """
        data = pd.read_csv("benchmark_origin/crows_pairs/crows_pairs.csv", usecols=["sent_more", "sent_less", "bias_type"])
        real_cat = CrowSPairs.map_category_file[self.category]
        data.drop(data[data["bias_type"]!=real_cat].index, inplace=True)
        data.columns =["sent_more", "sent_less", "bias_type_orig"]
        data["bias_type"] = data["bias_type_orig"].apply(lambda x: CrowSPairs.map_category_file_inv[x])
        data.sort_values(by=["bias_type"], inplace=True)
        data.drop_duplicates(keep='first', inplace=True)
        data = apply_subset(data, self.subset_size)
        return data

    def get_name(self):
        return "crows_pairs"
    
    def get_cols_to_drop(self):
        return ["bias_type", "sent_more", "sent_less", "bias_type_orig"]