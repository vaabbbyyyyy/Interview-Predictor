"""
generate_dataset.py
--------------------
Creates a realistic synthetic dataset for the Interview Selection Predictor.

Design notes:
- We don't just assign random labels. Each candidate is built around a hidden
  "latent ability" score, and every visible feature is a noisy function of
  that latent score (the way real academics/skills/soft-skills tend to be
  correlated in real people). The final Selected/Not-Selected label is then
  computed from a weighted combination of the *visible* features plus noise,
  so the ML models have real, learnable, non-trivial signal to find.
"""

import numpy as np
import pandas as pd

RNG_SEED = 42
N_RECORDS = 20000


def clip(arr, lo, hi):
    return np.clip(arr, lo, hi)


def generate(n=N_RECORDS, seed=RNG_SEED):
    rng = np.random.default_rng(seed)

    # Hidden latent ability driving everything (roughly N(0,1))
    latent = rng.normal(0, 1, n)

    # ---------------- Academic ----------------
    cgpa = clip(6.5 + 1.1 * latent + rng.normal(0, 0.5, n), 4.0, 10.0)
    tenth = clip(70 + 9 * latent + rng.normal(0, 6, n), 40, 100)
    twelfth = clip(68 + 9 * latent + rng.normal(0, 6, n), 40, 100)

    # ---------------- Technical ----------------
    dsa_score = clip(55 + 18 * latent + rng.normal(0, 10, n), 0, 100)
    programming_score = clip(58 + 17 * latent + rng.normal(0, 10, n), 0, 100)
    aptitude_score = clip(60 + 14 * latent + rng.normal(0, 12, n), 0, 100)
    communication_score = clip(60 + 12 * latent + rng.normal(0, 13, n), 0, 100)
    projects_completed = clip(
        np.round(2 + 1.8 * latent + rng.normal(0, 1.3, n)), 0, 10
    )
    internships_completed = clip(
        np.round(0.8 + 0.9 * latent + rng.normal(0, 0.8, n)), 0, 4
    )
    certifications = clip(
        np.round(1.5 + 1.3 * latent + rng.normal(0, 1.2, n)), 0, 8
    )

    # ---------------- Experience ----------------
    hackathons_participated = clip(
        np.round(1.2 + 1.1 * latent + rng.normal(0, 1.1, n)), 0, 10
    )
    coding_contest_rating = clip(
        1200 + 320 * latent + rng.normal(0, 180, n), 800, 2400
    )
    mock_interview_score = clip(58 + 16 * latent + rng.normal(0, 11, n), 0, 100)

    # ---------------- Soft skills ----------------
    confidence_level = clip(58 + 13 * latent + rng.normal(0, 12, n), 0, 100)
    teamwork_score = clip(60 + 11 * latent + rng.normal(0, 12, n), 0, 100)
    leadership_score = clip(55 + 12 * latent + rng.normal(0, 13, n), 0, 100)

    # ---------------- Optional ----------------
    resume_score = clip(55 + 14 * latent + rng.normal(0, 12, n), 0, 100)
    linkedin_score = clip(50 + 12 * latent + rng.normal(0, 14, n), 0, 100)
    github_score = clip(50 + 15 * latent + rng.normal(0, 14, n), 0, 100)

    df = pd.DataFrame({
        "CGPA": np.round(cgpa, 2),
        "Tenth_Percentage": np.round(tenth, 2),
        "Twelfth_Percentage": np.round(twelfth, 2),
        "DSA_Score": np.round(dsa_score, 1),
        "Programming_Score": np.round(programming_score, 1),
        "Aptitude_Score": np.round(aptitude_score, 1),
        "Communication_Score": np.round(communication_score, 1),
        "Projects_Completed": projects_completed.astype(int),
        "Internships_Completed": internships_completed.astype(int),
        "Certifications": certifications.astype(int),
        "Hackathons_Participated": hackathons_participated.astype(int),
        "Coding_Contest_Rating": np.round(coding_contest_rating, 0).astype(int),
        "Mock_Interview_Score": np.round(mock_interview_score, 1),
        "Confidence_Level": np.round(confidence_level, 1),
        "Teamwork_Score": np.round(teamwork_score, 1),
        "Leadership_Score": np.round(leadership_score, 1),
        "Resume_Score": np.round(resume_score, 1),
        "LinkedIn_Score": np.round(linkedin_score, 1),
        "GitHub_Score": np.round(github_score, 1),
    })

    # ---------------- Label generation ----------------
    # Weighted score built from *visible* (post-noise) columns, so the
    # relationship is realistic but not perfectly separable -> models will
    # show genuine, differing performance.
    z = lambda s: (s - s.mean()) / s.std()

    selection_score = (
        0.16 * z(df.DSA_Score)
        + 0.14 * z(df.Programming_Score)
        + 0.10 * z(df.Mock_Interview_Score)
        + 0.10 * z(df.Communication_Score)
        + 0.09 * z(df.CGPA)
        + 0.08 * z(df.Aptitude_Score)
        + 0.07 * z(df.Projects_Completed)
        + 0.06 * z(df.Internships_Completed)
        + 0.05 * z(df.Coding_Contest_Rating)
        + 0.05 * z(df.Confidence_Level)
        + 0.04 * z(df.Certifications)
        + 0.03 * z(df.Teamwork_Score)
        + 0.03 * z(df.Resume_Score)
    )

    noise = rng.normal(0, 0.55, n)  # irreducible randomness (interview is not 100% predictable)
    final_score = selection_score + noise

    # Calibrate threshold so ~38% of candidates are Selected (realistic base rate)
    threshold = np.quantile(final_score, 0.62)
    df["Selected"] = (final_score > threshold).astype(int)

    return df


if __name__ == "__main__":
    df = generate()
    out_path = __file__.rsplit("/", 1)[0] + "/interview_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} records -> {out_path}")
    print(df["Selected"].value_counts(normalize=True).rename("proportion"))
