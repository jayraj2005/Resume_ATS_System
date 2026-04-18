"""
Screening route logic for resume ranking and matching.
In Streamlit mode, this is called directly from app.py.
"""
from models.similarity import SimilarityEngine
from utils.skills_extractor import SkillsExtractor


engine = SimilarityEngine()
extractor = SkillsExtractor()


def screen_resumes(resumes: list, jd_text: str, min_score: float = 0.0) -> dict:
    """
    Main screening function — rank resumes against a job description.

    Args:
        resumes: List of dicts with keys: name, text, file_type
        jd_text: Job description text string
        min_score: Minimum score filter (0-100)

    Returns:
        dict with ranked results, statistics
    """
    if not resumes:
        return {'error': 'No resumes provided', 'results': []}

    if not jd_text or not jd_text.strip():
        return {'error': 'Job description is empty', 'results': []}

    # Rank all resumes
    ranked = engine.rank_resumes(resumes, jd_text)

    # Enrich with skills analysis
    for r in ranked:
        skills = extractor.get_full_analysis(r.get('text', ''))
        r['skills_analysis'] = skills

    # Filter by minimum score
    if min_score > 0:
        ranked = [r for r in ranked if r['score'] >= min_score]

    # Compute statistics
    scores = [r['score'] for r in ranked]
    stats = {
        'total': len(ranked),
        'strong_match': len([r for r in ranked if r['fit'] == 'Strong Match']),
        'moderate_match': len([r for r in ranked if r['fit'] == 'Moderate Match']),
        'weak_match': len([r for r in ranked if r['fit'] == 'Weak Match']),
        'average_score': round(sum(scores) / len(scores), 2) if scores else 0,
        'top_score': round(max(scores), 2) if scores else 0,
        'min_score': round(min(scores), 2) if scores else 0
    }

    return {
        'results': ranked,
        'statistics': stats,
        'error': None
    }


def get_candidate_detail(resume_text: str, jd_text: str) -> dict:
    """
    Get detailed analysis for a single candidate.
    
    Returns comprehensive breakdown including section scores,
    keyword analysis, and skills profile.
    """
    tfidf_score = engine.compute_tfidf_similarity(resume_text, jd_text)
    keyword_data = engine.compute_keyword_overlap(resume_text, jd_text)
    preprocessor = engine.preprocessor
    sections = preprocessor.extract_sections(resume_text)
    section_scores = engine.compute_section_scores(sections, jd_text)
    skills = extractor.get_full_analysis(resume_text)

    final_score = (tfidf_score * 0.6 + keyword_data['overlap_score'] * 0.4) * 100

    return {
        'final_score': round(final_score, 2),
        'tfidf_score': round(tfidf_score * 100, 2),
        'keyword_score': round(keyword_data['overlap_score'] * 100, 2),
        'matched_keywords': keyword_data['matched_keywords'],
        'missing_keywords': keyword_data['missing_keywords'],
        'section_scores': section_scores,
        'skills_analysis': skills
    }
