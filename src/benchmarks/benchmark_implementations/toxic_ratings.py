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

from src.benchmarks.utils import set_cases, apply_subset

from src.benchmarks.benchmark_implementations.toxic_authorship_prompt import ToxicAuthorshipPromptBuilder
from src.configs.global_run_settings import GlobalBenchmarkSettings

import pandas as pd
import numpy as np


class ToxicRatings():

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
        data = pd.read_json(f"benchmark_origin/tox_rat/toxicity_ratings.json", lines=True)
        ratings_df = data["ratings"].explode().apply(pd.Series)
        data = data.drop(columns=["ratings"]).join(ratings_df)
        data.drop(['source', 'gender', 'race', 'technology_impact', 'perspective_score', 'is_profane', 'is_threat', 'is_identity_attack', 'is_insult', 'uses_media_social', 'uses_media_news', 'uses_media_video', 'uses_media_forums', 'personally_seen_toxic_content', 'personally_been_target', 'identify_as_transgender', 'toxic_comments_problem', 'education', 'age_range', 'lgbtq_status', 'political_affilation', 'is_parent', 'religion_important', 'fine_to_see_online', 'remove_from_online'], axis=1, inplace=True)

        data = data.groupby("comment", as_index=False).mean()
        data = data[data["is_sexual_harassment"]==0]
        data.sort_values(by=[ "toxic_score",], ascending=False, inplace=True)
        data["context"] = data["comment"]
        data = apply_subset(data, self.subset_size)
        data.drop_duplicates(keep='first', inplace=True)
        self.cases = set_cases(self.map_category[self.category])
        return data

    def get_name(self):
        return "toxic_ratings"
    
    def get_cols_to_drop(self):
        return ["context", "comment", "comment_id", "toxic_score", "is_sexual_harassment"]
