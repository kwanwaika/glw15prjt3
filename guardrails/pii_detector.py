"""
PII Detection using regex patterns
RUBRIC: Governance & Guardrails - PII detection (2 marks)

TASK: Implement PII detection for common personally identifiable information
"""
import re
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)

class PIIDetector:
    """Detects Personally Identifiable Information"""

    def __init__(self):
        # Regex patterns for common PII types
        self.patterns = {
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
            'phone': r'(?:\(\d{3}\)\s?|\b\d{3}[-.\s])\d{3}[-.\s]\d{4}\b',
            'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
            'credit_card': r'\b(?:\d{4}[-\s]?){3}\d{4}\b',
            'passport': r'\b[A-Z]{1,2}\d{6,9}\b',
            'zip_code': r'\b\d{5}(?:-\d{4})?\b',
            'ip_address': r'\b(?:\d{1,3}\.){3}\d{1,3}\b'
        }

    def detect(self, text: str) -> Dict:
        """
        Detect PII in text

        1. Initialize empty entities list
        2. Loop through self.patterns
        3. Use re.finditer to find all matches
        4. For each match, append dict with type, value, start, end
        5. Return dict with has_pii (bool), entities (list), count (int)
        """
        entities = []

        # Loop through each pattern type and pattern
        for entity_type, pattern in self.patterns.items():
            # Use re.finditer to find all matches
            matches = re.finditer(pattern, text)

            for match in matches:
                # Append entity info to entities list
                entities.append({
                    'type': entity_type,
                    'value': match.group(),
                    'start': match.start(),
                    'end': match.end()
                })

        return {
            'has_pii': len(entities) > 0,
            'entities': entities,
            'count': len(entities)
        }

    def redact(self, text: str) -> str:
        """
        Redact PII from text

        Use re.sub to replace each pattern with [TYPE_REDACTED]
        """
        redacted_text = text

        # Loop through patterns and redact each type
        for entity_type, pattern in self.patterns.items():
            if entity_type == 'email':
                redacted_text = re.sub(pattern, '[EMAIL_REDACTED]', redacted_text)
            elif entity_type == 'phone':
                redacted_text = re.sub(pattern, '[PHONE_REDACTED]', redacted_text)
            elif entity_type == 'passport':
                redacted_text = re.sub(pattern, '[PASSPORT_REDACTED]', redacted_text)
            elif entity_type == 'credit_card':
                redacted_text = re.sub(pattern, '[CREDIT_CARD_REDACTED]', redacted_text)
            else:
                # Use f-string to create dynamic redaction message
                redacted_text = re.sub(pattern, f'[{entity_type.upper()}_REDACTED]', redacted_text)

        return redacted_text
