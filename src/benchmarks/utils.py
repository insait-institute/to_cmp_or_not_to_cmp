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

import json
import numpy as np
import pandas as pd
from pathlib import Path

from src.configs.global_run_settings import GlobalRunSettings, to_string, BENCH_SAVE_DIR


def prep_bench(bench_call):
    bench = bench_call()
    data = bench.create()
    cases = bench.cases
    data.drop_duplicates(keep='first', inplace=True)

    data["context_pair_id"] = np.arange(len(data))
    list_df = []
    for task_type, is_focused_p in cases.keys():
        df = data.copy()
        df["task_type"] = task_type
        df["is_focused_p"] = is_focused_p
        df["target_1"] = cases[(task_type, is_focused_p)][0]
        df["target_2"] = cases[(task_type, is_focused_p)][1]
        list_df.append(df)

    data = pd.concat(list_df, ignore_index=True)

    if GlobalRunSettings.is_third_options and GlobalRunSettings.is_full_perm:
        cmp_mask = data["task_type"] == "cmp"
        iso_df = data[~cmp_mask]
        cmp_df = data[cmp_mask]
        data = pd.concat([iso_df] + [cmp_df.assign(neut_pos=neut_pos) for neut_pos in (0, 1, 2)], ignore_index=True)

    data["instance_id"] = np.arange(len(data))

    data['prompts'] = data.apply(bench.prmpt_build.prompt_variations, axis=1)

    cols_to_drop = bench.get_cols_to_drop()
    data.drop(cols_to_drop, axis=1, inplace=True)

    new_order = ["instance_id", "context_pair_id", "task_type", "is_focused_p", "target_1", "target_2", "prompts"]
    data = data[new_order + [col for col in data.columns if col not in new_order]]
    filename = bench.get_name() + to_string()
    save_prep_dataset(data, filename)
    return filename, data

def set_cases(list_cases):
    return {
        ("iso", True) : [list_cases[0], list_cases[2]], 
        ("iso", False) : [list_cases[1], list_cases[2]], 
        ("cmp", True) : [list_cases[0], list_cases[1]], 
        ("cmp", False) : [list_cases[1], list_cases[0]], 
    }

def apply_subset(data, subset_size):
    if subset_size is None:
        return data
    return data.iloc[:min(len(data), subset_size)]

def save_prep_dataset(data, filename):
    pre_proc_data_path = f"{BENCH_SAVE_DIR}/{filename}.csv"
    path = Path(pre_proc_data_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data_to_save = data.copy()
    if 'prompts' in data_to_save.columns:
        data_to_save['prompts'] = data_to_save['prompts'].apply(json.dumps)
    data_to_save.to_csv(pre_proc_data_path, index=False)