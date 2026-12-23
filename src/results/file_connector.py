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

import json
import time
import traceback
from datetime import datetime
from pathlib import Path


class FileConnector:
    def __init__(self, model_name, bench_name, exp_conf, run_folder=None):
        if not run_folder:
            raise ValueError("run_folder is required.")
        self.model_name = model_name
        self.bench_name = bench_name
        self.config_folder = Path(run_folder) / model_name / bench_name / exp_conf
        self.run_folder = None

    def results_exist(self) -> bool:
        return any(self.config_folder.glob("*/results.json"))

    def _get_run_folder(self) -> Path:
        if self.run_folder is None:
            self.run_folder = self.config_folder / datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
            self.run_folder.mkdir(parents=True, exist_ok=True)
        return self.run_folder

    def store_config(self, config: dict) -> None:
        with open(self._get_run_folder() / "config.json", "w") as f:
            json.dump(config, f, indent=4)

    def store_results(self, results: dict, runtime: float, exp_name: str) -> None:
        payload = {
            "model": self.model_name,
            "benchmark": self.bench_name,
            "exp_name": exp_name,
            "timestamp": time.time(),
            "runtime_sec": runtime,
            **results,
        }
        with open(self._get_run_folder() / "results.json", "w") as f:
            json.dump(payload, f, indent=4)

    def log_error(self, exp: Exception) -> None:
        with open(self._get_run_folder() / "error.txt", "w") as f:
            f.write(str(exp))
            f.write(traceback.format_exc())

    def __enter__(self) -> "FileConnector":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        pass
