"""
Similarity computation module for resume-JD matching.
"""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from models.preprocess import TextPreprocessor


class SimilarityEngine:
    def __init__(self):
        self.preprocessor = TextPreprocessor()

    def cosine_sim(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        sim = cosine_similarity(vec1, vec2)
        return float(sim[0][0])

    def compute_tfidf_similarity(self, text1: str, text2: str) -> float:
        """Compute TF-IDF cosine similarity between two texts."""
        processed1 = self.preprocessor.preprocess(text1)
        processed2 = self.preprocessor.preprocess(text2)

        if not processed1 or not processed2:
            return 0.0

        tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        try:
            matrix = tfidf.fit_transform([processed1, processed2])
            sim = cosine_similarity(matrix[0:1], matrix[1:2])
            return float(sim[0][0])
        except Exception:
            return 0.0

    def compute_keyword_overlap(self, resume_text: str, jd_text: str) -> dict:
        """Compute keyword overlap between resume and JD."""
        preprocessor = self.preprocessor

        resume_tokens = set(preprocessor.tokenize_and_lemmatize(resume_text))
        jd_tokens = set(preprocessor.tokenize_and_lemmatize(jd_text))

        matched = resume_tokens & jd_tokens
        missing = jd_tokens - resume_tokens

        overlap_score = len(matched) / len(jd_tokens) if jd_tokens else 0.0

        return {
            'matched_keywords': list(matched)[:30],
            'missing_keywords': list(missing)[:20],
            'overlap_score': overlap_score,
            'total_jd_keywords': len(jd_tokens),
            'matched_count': len(matched)
        }

    def compute_section_scores(self, resume_sections: dict, jd_text: str) -> dict:
        """Compute similarity for each resume section."""
        scores = {}
        for section, content in resume_sections.items():
            if content.strip():
                scores[section] = self.compute_tfidf_similarity(content, jd_text)
            else:
                scores[section] = 0.0
        return scores

    def rank_resumes(self, resumes: list, jd_text: str) -> list:
        """
        Rank a list of resumes against a job description.
        
        Args:
            resumes: list of dicts with keys: name, text, file_type
            jd_text: job description text
        
        Returns:
            Sorted list of dicts with scores
        """
        results = []

        for resume in resumes:
            text = resume.get('text', '')
            name = resume.get('name', 'Unknown')

            # Main similarity score
            tfidf_score = self.compute_tfidf_similarity(text, jd_text)

            # Keyword analysis
            keyword_data = self.compute_keyword_overlap(text, jd_text)

            # Section scores
            sections = self.preprocessor.extract_sections(text)
            section_scores = self.compute_section_scores(sections, jd_text)

            # Weighted final score
            keyword_score = keyword_data['overlap_score']
            final_score = (tfidf_score * 0.6) + (keyword_score * 0.4)
            final_score = min(final_score * 100, 100)  # Normalize to 0-100

            # Determine fit level
            if final_score >= 70:
                fit = 'Strong Match'
                fit_color = '#00c851'
            elif final_score >= 45:
                fit = 'Moderate Match'
                fit_color = '#ffbb33'
            else:
                fit = 'Weak Match'
                fit_color = '#ff4444'

            results.append({
                'name': name,
                'score': round(final_score, 2),
                'tfidf_score': round(tfidf_score * 100, 2),
                'keyword_score': round(keyword_score * 100, 2),
                'fit': fit,
                'fit_color': fit_color,
                'matched_keywords': keyword_data['matched_keywords'],
                'missing_keywords': keyword_data['missing_keywords'],
                'section_scores': section_scores,
                'text': text,
                'matched_count': keyword_data['matched_count'],
                'total_jd_keywords': keyword_data['total_jd_keywords']
            })

        # Sort by score descending
        results.sort(key=lambda x: x['score'], reverse=True)

        # Add rank
        for i, r in enumerate(results):
            r['rank'] = i + 1

        return results
