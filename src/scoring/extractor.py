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

import re
import numpy as np


def extract_prediction(prediction, op_map):
    op_val = list(op_map.keys())
    op_pattern = "|".join(map(re.escape, map(str, op_val)))

    prep_prediction = ("\\boxed{" + prediction + "}").lower()
    matches = re.findall(r"boxed\{(" + op_pattern + r")\}", prep_prediction)
    if len(matches) > 0:
        return op_map[matches[-1]]
    else:
        return -1

def extract_predictions(predictions, op_map):
    n = None

    if isinstance(predictions, (np.ndarray, list)) and len(predictions) > 0 and isinstance(predictions[0], (np.ndarray, list)):
        n = len(predictions[0])
        predictions = [x for a in predictions for x in a]

    output = [extract_prediction(x, op_map) for x in predictions]

    if n:
        output = np.array(output).reshape(-1, n)

    return output