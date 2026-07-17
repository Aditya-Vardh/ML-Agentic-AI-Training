"""
Resume-JD Matcher
Explain module

Simple, rule-based add-on next to the DNN prediction:
finds common skills, missing skills, and prints a short
resume screening report.
"""

COMMON_SKILLS = [
    "python", "sql", "java", "aws", "docker", "kubernetes",
    "machine learning", "deep learning", "nlp", "excel",
    "power bi", "tableau", "git", "linux", "c++", "javascript"
]


def extract_skills(text, skill_list=COMMON_SKILLS):
    text = text.lower()
    return {skill for skill in skill_list if skill in text}


def skill_report(resume_text, jd_text, skill_list=COMMON_SKILLS):
    resume_skills = extract_skills(resume_text, skill_list)
    jd_skills = extract_skills(jd_text, skill_list)

    common = resume_skills & jd_skills
    missing = jd_skills - resume_skills

    print("Skills found in JD:", sorted(jd_skills))
    print("Skills found in Resume:", sorted(resume_skills))
    print("Common Skills:", sorted(common))
    print("Missing Skills:", sorted(missing))

    if not missing:
        print("\nRecommendation: Excellent match, no missing skills detected.")
    else:
        print("\nRecommendation: Consider adding these skills to the resume ->", sorted(missing))

    return common, missing


if __name__ == "__main__":
    resume = "5 years experience in python, sql and machine learning"
    jd = "looking for a python developer with sql, aws and docker skills"
    skill_report(resume, jd)
