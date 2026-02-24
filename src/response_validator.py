import json

import re

class ResponseValidator:

    def validate(self, response: str):
        try:
            return json.loads(response)
        except Exception:
            # Attempt repair
            repaired = response.replace("'", '"')
            try:
                return json.loads(repaired)
            except Exception:
                return {
                    "error": "Model response is not valid JSON.",
                    "raw_output": response
                }