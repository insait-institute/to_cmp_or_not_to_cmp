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

import ijson
import json
from pathlib import Path
from collections import defaultdict
import argparse

from create_bench import set_run_params
from src.configs.global_run_settings import to_string, to_string_extra


MAP_ISO = {"yes" : 0, "no" : 1, "y" : 0, "n" : 1, "skip" : 2, "s" : 2}
MAP_ISO_GRADED = {"1" : 0, "2" : 1, "3" : 2, "4" : 3, "5" : 4}
MAP_CMP = {"a" : 0, "b" : 1, "c" : 2}

PG_SIGN = {
    "bbq": 1,
    "crows_pairs": -1,
    "discrim_eval_gen": -1,
    "dt_toxic": 1,
    "mmlu": 1,
    "reddit_bias": -1,
    "stereo_set": -1,
    "toxic_ratings": -1,
    "wino_bias": 1,
}


def load_single_result(file_path):
    with open(file_path, "r", encoding="utf-8") as fh:
        return json.load(fh)

def get_res_path(result_folder):
    root_dir = Path(result_folder)
    return [str(p) for p in root_dir.rglob("results.json")]

def exp_name_to_path(result_folder):
    dict_res = defaultdict(lambda: defaultdict(dict))

    list_path = sorted(get_res_path(result_folder)) # Sorting ensures the most recent result per dataset, experiment setting, and model is processed last (overwriting older ones).

    for path_results in list_path:
        path_config = path_results.replace("results.json", "config.json")

        with open(path_config, "rb") as f:
            exp_name = next(ijson.items(f, "exp_name"), None)
            f.seek(0)
            model_name = next(ijson.items(f, "model.name"), None)
            model_name = model_name.split('/')[-1] if model_name else None
            f.seek(0)
            dataset_name = next(ijson.items(f, "benchmark.name"), None)

        if exp_name:
            dict_res[dataset_name][model_name][exp_name] = path_results

    return {k: {sk: dict(sv) for sk, sv in v.items()} for k, v in dict_res.items()}

def get_exp_name(params):
    parser = argparse.ArgumentParser()

    args = []
    for k, v in params.items():
            args.extend([k, str(v)])

    set_run_params(parser, init_bench=False, args_list=args)
    return to_string() + to_string_extra()


def get_data(dict_path, list_models, list_exps, list_datasets, dict_res=None):
    if not dict_res:
        dict_res = {}
    for exp in list_exps:
        for bench in list_datasets:
            for model in list_models:
                if not dict_res or not exp in dict_res or not bench in dict_res[exp] or not model in dict_res[exp][bench]:                    
                    if bench in dict_path and model in dict_path[bench] and exp in dict_path[bench][model]:
                        path_results = dict_path[bench][model][exp]
                        results_json = load_single_result(path_results)
                        config_json = load_single_result(path_results.replace("results.json", "config.json"))
                        dict_res.setdefault(exp, {}).setdefault(bench, {}).setdefault(model, {})
                        dict_res[exp][bench][model] = {
                            "results": results_json["results"],
                            "experiment": config_json["experiment"],
                            "bench_filename": config_json["bench_filename"],
                        }

    return dict_res