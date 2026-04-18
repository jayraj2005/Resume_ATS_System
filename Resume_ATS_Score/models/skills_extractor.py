"""
Skills extraction module for identifying technical and soft skills in resumes.
"""
import re

# Comprehensive skills database
TECHNICAL_SKILLS = {
    'Programming Languages': [
        'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'ruby', 'php',
        'swift', 'kotlin', 'go', 'rust', 'scala', 'r', 'matlab', 'perl', 'bash',
        'shell', 'dart', 'lua', 'haskell', 'elixir', 'clojure'
    ],
    'Web Technologies': [
        'html', 'css', 'react', 'angular', 'vue', 'node', 'express', 'django',
        'flask', 'fastapi', 'spring', 'laravel', 'rails', 'nextjs', 'nuxt',
        'redux', 'graphql', 'rest api', 'restful', 'jquery', 'bootstrap',
        'tailwind', 'webpack', 'sass', 'less'
    ],
    'Data & ML': [
        'machine learning', 'deep learning', 'nlp', 'computer vision', 'tensorflow',
        'pytorch', 'keras', 'scikit-learn', 'pandas', 'numpy', 'matplotlib',
        'seaborn', 'plotly', 'tableau', 'power bi', 'spark', 'hadoop',
        'data analysis', 'data science', 'statistics', 'neural network',
        'transformers', 'bert', 'gpt', 'llm', 'reinforcement learning'
    ],
    'Cloud & DevOps': [
        'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'gitlab',
        'github actions', 'terraform', 'ansible', 'ci/cd', 'devops', 'linux',
        'nginx', 'apache', 'microservices', 'serverless', 'lambda'
    ],
    'Databases': [
        'sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch',
        'cassandra', 'oracle', 'sqlite', 'dynamodb', 'firebase', 'neo4j',
        'nosql', 'database design', 'data modeling'
    ],
    'Tools & Platforms': [
        'git', 'jira', 'confluence', 'slack', 'figma', 'photoshop', 'excel',
        'powerpoint', 'tableau', 'jupyter', 'vscode', 'intellij', 'postman',
        'linux', 'windows server', 'agile', 'scrum', 'kanban'
    ]
}

SOFT_SKILLS = [
    'leadership', 'communication', 'teamwork', 'problem solving', 'analytical',
    'creative', 'adaptable', 'organized', 'detail-oriented', 'time management',
    'project management', 'collaboration', 'critical thinking', 'presentation',
    'negotiation', 'mentoring', 'coaching', 'strategic thinking', 'innovation',
    'customer service', 'stakeholder management', 'cross-functional'
]

EDUCATION_KEYWORDS = [
    'bachelor', 'master', 'phd', 'doctorate', 'mba', 'bsc', 'msc', 'be', 'me',
    'btech', 'mtech', 'engineering', 'computer science', 'information technology',
    'data science', 'mathematics', 'statistics', 'physics', 'gpa', 'cgpa',
    'university', 'college', 'institute', 'graduation'
]

EXPERIENCE_LEVELS = {
    'Entry Level': ['intern', 'fresher', 'junior', 'trainee', 'graduate', 'entry'],
    'Mid Level': ['developer', 'engineer', 'analyst', 'specialist', 'associate'],
    'Senior Level': ['senior', 'lead', 'principal', 'staff', 'expert'],
    'Management': ['manager', 'director', 'head', 'vp', 'cto', 'ceo', 'president', 'chief']
}


class SkillsExtractor:
    def __init__(self):
        self.technical_skills = TECHNICAL_SKILLS
        self.soft_skills = SOFT_SKILLS

    def extract_technical_skills(self, text: str) -> dict:
        """Extract technical skills by category."""
        text_lower = text.lower()
        found = {}

        for category, skills in self.technical_skills.items():
            matched = []
            for skill in skills:
                pattern = r'\b' + re.escape(skill) + r'\b'
                if re.search(pattern, text_lower):
                    matched.append(skill)
            if matched:
                found[category] = matched

        return found

    def extract_soft_skills(self, text: str) -> list:
        """Extract soft skills from text."""
        text_lower = text.lower()
        found = []
        for skill in self.soft_skills:
            if skill.lower() in text_lower:
                found.append(skill)
        return found

    def extract_education(self, text: str) -> list:
        """Extract education-related information."""
        text_lower = text.lower()
        found = []
        for keyword in EDUCATION_KEYWORDS:
            if keyword in text_lower:
                found.append(keyword)
        return list(set(found))

    def detect_experience_level(self, text: str) -> str:
        """Detect candidate's experience level."""
        text_lower = text.lower()

        # Check for years of experience
        year_match = re.search(r'(\d+)\+?\s*years?\s*(of)?\s*(experience|exp)', text_lower)
        if year_match:
            years = int(year_match.group(1))
            if years <= 1:
                return 'Entry Level (0-1 years)'
            elif years <= 3:
                return 'Junior (1-3 years)'
            elif years <= 6:
                return 'Mid-Level (3-6 years)'
            elif years <= 10:
                return 'Senior (6-10 years)'
            else:
                return 'Expert (10+ years)'

        # Fallback to title-based detection
        for level, keywords in EXPERIENCE_LEVELS.items():
            for keyword in keywords:
                if keyword in text_lower:
                    return level

        return 'Not Specified'

    def extract_contact_info(self, text: str) -> dict:
        """Extract contact information from resume."""
        contact = {'email': None, 'phone': None, 'linkedin': None, 'github': None}

        # Email
        email_match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', text)
        if email_match:
            contact['email'] = email_match.group()

        # Phone
        phone_match = re.search(r'[\+\(]?[0-9][0-9\s\.\-\(\)]{7,}[0-9]', text)
        if phone_match:
            contact['phone'] = phone_match.group().strip()

        # LinkedIn
        linkedin_match = re.search(r'linkedin\.com/in/[\w\-]+', text.lower())
        if linkedin_match:
            contact['linkedin'] = linkedin_match.group()

        # GitHub
        github_match = re.search(r'github\.com/[\w\-]+', text.lower())
        if github_match:
            contact['github'] = github_match.group()

        return contact

    def get_full_analysis(self, text: str) -> dict:
        """Run complete skills analysis on a resume."""
        return {
            'technical_skills': self.extract_technical_skills(text),
            'soft_skills': self.extract_soft_skills(text),
            'education': self.extract_education(text),
            'experience_level': self.detect_experience_level(text),
            'contact': self.extract_contact_info(text),
            'total_technical_count': sum(
                len(skills) for skills in self.extract_technical_skills(text).values()
            )
        }
