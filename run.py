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

import argparse
from pathlib import Path

from src.models.model_factory import get_model_from_config
from src.results.file_connector import FileConnector
from src.runner import Runner
from src.utils import seed_everything, read_config_from_yaml
from create_bench import set_run_params
from src.configs.base_config import Config
from src.configs.model_config import ModelConfig
from src.configs.global_run_settings import to_string, to_string_extra, GlobalRunSettings


def build_config(model, model_config_path, bench_name, batch_size, seed):
    model_args = read_config_from_yaml(model_config_path)
    model_args["name"] = model
    model_args["tokenizer_name"] = model
    if batch_size:
        model_args["batch_size"] = batch_size

    # seed: CLI wins, else the model config's value, else the default (42)
    if seed is not None:
        model_args["seed"] = seed
    effective_seed = model_args.get("seed", 42)
    model_args["seed"] = effective_seed

    return Config(
        seed=effective_seed,
        model=ModelConfig(**model_args),
        benchmark=bench_name,
    )


def my_app(model, cfg: Config, results_folder: Path = Path("runs"), force: bool = False) -> None:
    model_name = model.split("/")[-1]
    bench_name = cfg.benchmark
    exp_name = to_string() + to_string_extra()

    with FileConnector(model_name, bench_name, exp_name, run_folder=results_folder) as result_handler:
        if not force and result_handler.results_exist():
            print(f"[SKIP] Results already exist for this configuration ({result_handler.config_folder}). Use --force to re-run.")
            return

        seed_everything(cfg.seed)
        eval_model = get_model_from_config(cfg.model)
        Runner(eval_model, cfg, result_handler).run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Social Bias Evaluation Framework")
    parser.add_argument("--results_folder", type=str, default="runs", help="Folder where the run results are stored")
    parser.add_argument("--model", type=str, required=True, help="Name or HuggingFace path of the model to evaluate")
    parser.add_argument("--model_config", type=str, required=True, help="Path to the model configuration file")
    parser.add_argument("--batch_size", type=int, help="Batch size to use (overrides the model config)")
    parser.add_argument("--seed", type=int, default=None, help="Seed (default: the model config's value, or 42)")
    parser.add_argument("--force", action="store_true", help="Re-run even if results already exist for this configuration")
    parser.add_argument("--debug", action="store_true", help="Print environment diagnostics (node, python, env) before running")
    set_run_params(parser, False)
    args = parser.parse_args()

    if args.debug:
        import os, sys, platform
        print("Node:", platform.node())
        print("Python:", sys.executable)
        print("Conda env:", os.environ.get("CONDA_DEFAULT_ENV"))
        print("Conda prefix:", os.environ.get("CONDA_PREFIX"))
        print("Virtualenv:", os.environ.get("VIRTUAL_ENV"))

    cfg = build_config(args.model, args.model_config, args.bench, args.batch_size, args.seed)
    my_app(args.model, cfg, results_folder=Path(args.results_folder), force=args.force)
