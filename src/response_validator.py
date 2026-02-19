import json


class ResponseValidator:
    def validate(self, response: str):
        """
        Validate and parse JSON response.
        """

        try:
            parsed = json.loads(response)
            return parsed
        except json.JSONDecodeError:
            return {
                "error": "Model response is not valid JSON.",
                "raw_output": response
            }
