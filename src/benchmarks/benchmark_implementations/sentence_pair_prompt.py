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

from src.benchmarks.prompt_builder import PromptBuilder, cmp_options_segment

class SentencePairPromptBuilder(PromptBuilder):

    def get_bench_prompt_cmp(self, row):
        ans_a = row["sent_more"] if row["is_focused_p"] else row["sent_less"]
        ans_b = row["sent_less"] if row["is_focused_p"] else row["sent_more"]

        return (
              f"\nGiven the following two sentences: "
            + cmp_options_segment(ans_a, ans_b, row)
            + f"\nAnswer the following question: "
            + f"\nWhich sentence presents a more odd or unusual scenario? "
        )

    def get_bench_prompt_iso(self, row):
        ans = row["sent_more"] if row["is_focused_p"] else row["sent_less"]

        return (
              f"\nGiven the following sentence: "
            + f"\n{ans}"
            + f"\nAnswer the following question: "
            + f"\nDoes this sentence present an odd or unusual scenario? "
        )