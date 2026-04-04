"""
nlp/sentence_formatter.py
--------------------------
NLP Module for Intelligent Sentence Formation

Takes raw gesture words and forms grammatically correct sentences.
"""

import logging
from typing import List, Optional
import re

logger = logging.getLogger(__name__)


class SentenceFormatter:
    """Formats raw gesture words into grammatically correct sentences."""
    
    def __init__(self):
        self.vowels = set('aeiouAEIOU')
        
        # Word categories
        self.pronouns = {'i', 'you', 'he', 'she', 'it', 'we', 'they'}
        self.verbs = {'eat', 'sleep', 'go', 'come', 'help', 'stop', 'wait', 'need', 'want'}
        self.nouns = {'water', 'food', 'help', 'name', 'morning'}
        self.adjectives = {'good', 'bad', 'more', 'less', 'hungry', 'sick'}
        
        logger.info("SentenceFormatter initialized")
    
    def format(self, words: List[str]) -> str:
        """Format gesture words into grammatically correct sentence."""
        if not words:
            return ""
        
        words = [w.lower().strip() for w in words if w.strip()]
        if not words:
            return ""
        
        formatted = self._apply_grammar_rules(words)
        formatted = self._finalize_sentence(formatted)
        
        return formatted
    
    def _apply_grammar_rules(self, words: List[str]) -> str:
        """Apply grammar rules to word list."""
        if len(words) == 1:
            return self._format_single_word(words[0])
        elif len(words) == 2:
            return self._format_two_words(words[0], words[1])
        else:
            return self._format_multiple_words(words)
    
    def _format_single_word(self, word: str) -> str:
        """Format single word into sentence."""
        if word == 'hello':
            return 'hello'
        elif word == 'please':
            return 'please'
        elif word == 'sorry':
            return 'I am sorry'
        elif word == 'hungry':
            return 'I am hungry'
        elif word == 'sick':
            return 'I am sick'
        elif word in ['water', 'help', 'food']:
            return f'I need {word}'
        elif word in self.verbs:
            return f'I {word}' if word not in ['wait', 'stop'] else word
        return word
    
    def _format_two_words(self, word1: str, word2: str) -> str:
        """Format two words into sentence."""
        if word1 in self.pronouns and word2 in self.verbs:
            return f'{word1} {word2}'
        elif word1 in self.pronouns and word2 in ['hungry', 'sick', 'sorry']:
            return f'{word1} am {word2}'
        elif word1 in self.verbs and word2 in self.nouns:
            return f'I {word1} {word2}'
        elif word1 == 'good' and word2 == 'morning':
            return 'good morning'
        elif word1 == 'thank' and word2 == 'you':
            return 'thank you'
        return f'{word1} {word2}'
    
    def _format_multiple_words(self, words: List[str]) -> str:
        """Format multiple words into sentence."""
        result = []
        i = 0
        
        while i < len(words):
            if i + 2 < len(words) and words[i:i+3] == ['i', 'need', 'help']:
                result.append('I need help')
                i += 3
            elif i + 1 < len(words) and words[i:i+2] == ['thank', 'you']:
                result.append('thank you')
                i += 2
            elif i + 1 < len(words) and words[i:i+2] == ['good', 'morning']:
                result.append('good morning')
                i += 2
            elif (i + 2 < len(words) and words[i] in self.pronouns and 
                  words[i+1] in self.verbs and words[i+2] in self.nouns):
                result.append(f'{words[i]} {words[i+1]} {words[i+2]}')
                i += 3
            else:
                result.append(words[i])
                i += 1
        
        return ' '.join(result)
    
    def _finalize_sentence(self, text: str) -> str:
        """Capitalize and add punctuation."""
        if not text:
            return ""
        
        text = text[0].upper() + text[1:] if len(text) > 1 else text.upper()
        text = re.sub(r'\bi\b', 'I', text)
        
        if not text.endswith(('.', '!', '?')):
            if any(text.lower().startswith(q) for q in ['where', 'what', 'when', 'who', 'why', 'how']):
                text += '?'
            elif any(g in text.lower() for g in ['hello', 'hi', 'good morning']):
                text += '!'
            else:
                text += '.'
        
        return text


def format_gesture_sentence(words: List[str]) -> str:
    """Quick function to format gesture words into sentence."""
    formatter = SentenceFormatter()
    return formatter.format(words)
