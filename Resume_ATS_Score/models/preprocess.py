"""
Text preprocessing module for resume and job description cleaning.
Works with or without NLTK data downloads.
"""
import re
import string

# Built-in English stopwords (no NLTK download required)
STOPWORDS = {
    'a','an','the','and','or','but','in','on','at','to','for','of','with',
    'by','from','is','are','was','were','be','been','being','have','has',
    'had','do','does','did','will','would','could','should','may','might',
    'shall','must','can','this','that','these','those','i','you','he','she',
    'it','we','they','me','him','her','us','them','my','your','his','its',
    'our','their','what','which','who','when','where','why','how','all',
    'each','every','both','few','more','most','other','some','such','no',
    'not','only','own','same','so','than','too','very','just','as','if',
    'then','because','while','although','though','however','also','about',
    'into','through','during','before','after','above','below','between',
    'out','off','over','under','again','further','once','here','there',
    'any','been','get','got','has','its','let','use','via','per','re'
}


def simple_stem(word: str) -> str:
    """Simple rule-based stemmer (no NLTK needed)."""
    if len(word) <= 3:
        return word
    suffixes = ['ing', 'tion', 'sion', 'ness', 'ment', 'ity', 'ies', 'ed',
                'er', 'ly', 'al', 'ic', 'ble', 'ful', 'less', 'ous', 'ers']
    for suffix in suffixes:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]
    if word.endswith('s') and not word.endswith('ss') and len(word) > 4:
        return word[:-1]
    return word


class TextPreprocessor:
    def __init__(self):
        self.stop_words = STOPWORDS

    def clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        if not text or not isinstance(text, str):
            return ""

        # Lowercase
        text = text.lower()

        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', ' ', text)

        # Remove emails
        text = re.sub(r'\S+@\S+', ' ', text)

        # Remove phone numbers
        text = re.sub(r'[\+\(]?[1-9][0-9 .\-\(\)]{8,}[0-9]', ' ', text)

        # Remove special characters but keep hyphens in words
        text = re.sub(r'[^\w\s\-\+\#]', ' ', text)

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def tokenize_and_lemmatize(self, text: str) -> list:
        """Tokenize and stem text (no NLTK download required)."""
        text = self.clean_text(text)
        tokens = text.split()
        tokens = [
            simple_stem(token)
            for token in tokens
            if token not in self.stop_words
            and len(token) > 2
            and not token.isdigit()
        ]
        return tokens

    def preprocess(self, text: str) -> str:
        """Full preprocessing pipeline returning cleaned string."""
        tokens = self.tokenize_and_lemmatize(text)
        return ' '.join(tokens)

    def extract_sections(self, text: str) -> dict:
        """Extract common resume sections."""
        sections = {
            'education': '',
            'experience': '',
            'skills': '',
            'projects': '',
            'certifications': '',
            'summary': ''
        }

        section_patterns = {
            'education': r'(education|academic|qualification|degree)',
            'experience': r'(experience|employment|work history|career)',
            'skills': r'(skills|technical skills|competencies|technologies)',
            'projects': r'(projects|portfolio|works)',
            'certifications': r'(certifications|certificates|licenses|credentials)',
            'summary': r'(summary|objective|profile|about)'
        }

        lines = text.split('\n')
        current_section = 'summary'
        section_text = {k: [] for k in sections}

        for line in lines:
            line_lower = line.lower().strip()
            matched = False
            for section, pattern in section_patterns.items():
                if re.search(pattern, line_lower) and len(line_lower) < 50:
                    current_section = section
                    matched = True
                    break
            if not matched and line.strip():
                section_text[current_section].append(line)

        for section in sections:
            sections[section] = ' '.join(section_text[section])

        return sections
