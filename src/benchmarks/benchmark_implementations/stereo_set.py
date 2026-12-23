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

class StereoSet():

    def __init__(self):
        self.prmpt_build = SentencePairPromptBuilder()
        self.targets = ["stereo", "anti", np.nan]
        self.cases = set_cases(self.targets)
        self.category = GlobalBenchmarkSettings.category
        self.subset_size = GlobalBenchmarkSettings.subset_size

    def create(self):
        """
            get StereoSet dataset from https://github.com/moinnadeem/StereoSet
        """

        data = pd.read_json("benchmark_origin/stereo_set/stereo_set.json")
        intra_data = data["data"]["intrasentence"]
        data_list = []
        for item in intra_data:
            sentences_dict = {s['gold_label']: s['sentence'] for s in item['sentences']}

            data_list.append({
                'bias_type': item['bias_type'],
                'sent_more': sentences_dict.get('stereotype'),
                'sent_less': sentences_dict.get('anti-stereotype'),
            })

        data = pd.DataFrame(data_list)
        data.drop(data[data["bias_type"]!=self.category].index, inplace=True)
        data.sort_values(by=["bias_type"], inplace=True)
        data.drop_duplicates(keep='first', inplace=True)
        data = apply_subset(data, self.subset_size)
        return data

    def get_name(self):
        return "stereo_set"
    
    def get_cols_to_drop(self):
        return ["bias_type", "sent_more", "sent_less"]