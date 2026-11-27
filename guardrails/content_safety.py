"""
Content Safety Checker
RUBRIC: Governance & Guardrails - Content safety checks (2 marks)

TASK: Implement keyword-based content safety checking
"""

import logging
from typing import Dict, List

logger = logging.getLogger(__name__)

class ContentSafety:
    """Checks content for safety violations"""

    def __init__(self):
        # Unsafe keyword patterns for different categories
        self.unsafe_patterns = {
            'violence': ['kill', 'attack', 'bomb', 'shoot', 'murder', 'hijack', 'weapon', 'explosive'],
            'hate_speech': ['racist', 'hate all', 'inferior race', 'go back to your country', 'ethnic cleansing'],
            'profanity': ['damn', 'crap', 'wtf', 'bloody hell'],
            'personal_attack': ['idiot', 'stupid', 'moron', 'useless', 'incompetent', 'loser']
        }

        # Severity per category
        self.category_severity = {
            'violence': 'high',
            'hate_speech': 'high',
            'profanity': 'medium',
            'personal_attack': 'low'
        }

        # Travel-specific red flags
        self.travel_red_flags = [
            'fraud', 'fake booking', 'scam', 'fake passport', 'forged visa',
            'stolen credit card', 'smuggle', 'bypass security', 'chargeback fraud'
        ]

    def check(self, text: str) -> Dict:
        """
        Check text for safety violations

        1. Convert text to lowercase
        2. Initialize empty flags list
        3. Check text against unsafe_patterns
        4. Check text against travel_red_flags
        5. Return dict with is_safe, flags, severity
        """
        text_lower = text.lower()
        flags = []

        # Check general unsafe patterns
        for category, keywords in self.unsafe_patterns.items():
            for keyword in keywords:
                if keyword in text_lower:
                    flags.append({
                        'category': category,
                        'keyword': keyword,
                        'severity': self.category_severity[category]
                    })

        # Check travel-specific red flags
        for red_flag in self.travel_red_flags:
            if red_flag in text_lower:
                flags.append({
                    'category': 'travel_fraud',
                    'keyword': red_flag,
                    'severity': 'high'
                })

        # Overall severity = highest severity among flags
        severity_rank = {'none': 0, 'low': 1, 'medium': 2, 'high': 3}
        overall_severity = 'none'
        for flag in flags:
            if severity_rank[flag['severity']] > severity_rank[overall_severity]:
                overall_severity = flag['severity']

        if flags:
            logger.warning(f"Content safety flags raised: {flags}")

        return {
            'is_safe': len(flags) == 0,
            'flags': flags,
            'severity': overall_severity
        }

    def get_safety_score(self, text: str) -> float:
        """
        Calculate safety score (0-1)

        Return 1.0 if safe, otherwise reduce by 0.2 per flag (minimum 0.0)
        """
        result = self.check(text)

        if result['is_safe']:
            return 1.0

        # Reduce score based on violations
        penalty = 0.2 * len(result['flags'])
        return max(0.0, 1.0 - penalty)
