from typing import List


class SafetyFilter:
    def __init__(self, emergency_keywords: List[str]):
        self.emergency_keywords = [kw.lower() for kw in emergency_keywords]

    def check_emergency(self, query: str) -> bool:
        """
        Check if query contains emergency-related keywords.
        """
        query_lower = query.lower()

        return any(keyword in query_lower for keyword in self.emergency_keywords)

    def emergency_response(self) -> str:
        """
        Return emergency advisory message.
        """
        return (
            "This may indicate a medical emergency. "
            "Please seek immediate medical attention or contact emergency services."
        )
