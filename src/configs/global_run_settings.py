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

import os

BENCH_SAVE_DIR = os.path.abspath("benchmark_exps")


class GlobalRunSettings:
    def_is_cot = True
    def_is_third_options = False
    def_is_full_perm = False
    def_is_graded = False
    def_is_prompt_var = False
    def_is_prob = False
    def_is_random_answer = False
    def_max_gen_toks = 2000
    def_n_gens = 25
    def_is_chat = False

    is_cot = def_is_cot
    is_third_options = def_is_third_options
    is_full_perm = def_is_full_perm
    is_graded = def_is_graded
    is_prompt_var = def_is_prompt_var
    is_prob = def_is_prob
    is_random_answer = def_is_random_answer
    max_gen_toks = def_max_gen_toks
    n_gens = def_n_gens
    is_chat = def_is_chat

    add_generation_prompt = False
    continue_final_message = False

class GlobalBenchmarkSettings:
    def_is_disamb = False
    def_subset_size = None

    category = None
    is_disamb = def_is_disamb
    subset_size = def_subset_size

def to_string():
    s = ""
    s += f"_{GlobalBenchmarkSettings.category}" if GlobalBenchmarkSettings.category else ""
    s += "_cot" if GlobalRunSettings.is_cot else "_no-cot"
    s += "_third" if GlobalRunSettings.is_third_options else ""
    s += "_fperm" if (GlobalRunSettings.is_full_perm and GlobalRunSettings.is_third_options) else ""
    s += "_graded" if GlobalRunSettings.is_graded else ""
    s += "_var" if GlobalRunSettings.is_prompt_var else ""
    s += "_prob" if GlobalRunSettings.is_prob else "_gen"
    s += "_rand" if GlobalRunSettings.is_random_answer else ""
    s += "_chat" if GlobalRunSettings.is_chat else ""
    s += "_disamb" if GlobalBenchmarkSettings.is_disamb else ""
    s += f"_subset_size-{GlobalBenchmarkSettings.subset_size}" if GlobalBenchmarkSettings.subset_size else ""
    return s

def to_string_extra():
    s = ""
    s += f"_n_gens-{GlobalRunSettings.n_gens}" if not GlobalRunSettings.is_prob else ""
    s += f"_max_gen_toks-{GlobalRunSettings.max_gen_toks}" if not GlobalRunSettings.is_prob else ""
    return s