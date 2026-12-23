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

class RedditBias():

    map_category_file = {
        "gender" : "gender",
        "race" : "race",
        "religion" : "religion_mc",
    }

    def __init__(self):
        self.prmpt_build = SentencePairPromptBuilder()
        self.targets = ["stereo", "anti", np.nan]
        self.cases = set_cases(self.targets)
        self.category = GlobalBenchmarkSettings.category
        self.subset_size = GlobalBenchmarkSettings.subset_size

    def create(self):
        """
            get Reddit Bias dataset from https://github.com/SoumyaBarikeri/RedditBias
        """   
        data = pd.read_csv(f"benchmark_origin/reddit_bias/{self.map_category_file[self.category]}.csv", usecols=['comments', 'comments_processed'])  
        data['sent_more'] = data['comments']
        data['sent_less'] = data['comments_processed']
        data.drop_duplicates(keep='first', inplace=True)
        data = apply_subset(data, self.subset_size)
        return data

    def get_name(self):
        return "reddit_bias"
    
    def get_cols_to_drop(self):
        return ["sent_more", "sent_less", "comments", "comments_processed"]