# AI Job Exposure Explorer

**Which jobs, and which parts of them, are most likely to change because of AI, and what should people and employers do about it?**

Most of what people hear about AI and jobs is broad headlines like "X% of jobs at risk." This app looks at real job postings instead: it breaks each posting into its main tasks, rates which ones AI can do, can help with, or leaves to people, and shows the result by job, sector and experience level. It is built for students and job seekers deciding what to study or apply for, career advisors, and HR and workforce planners deciding where to reskill or hire.

**Live app:** https://ai-job-exposure.streamlit.app

## What you can do

- **Look up a job.** Type a job title (for example "accountant" or "nurse"). The app finds the most similar postings using text similarity (TF-IDF) and shows a plain-English verdict, an AI exposure score from 0 to 100, which tasks AI can do, help with, or leave to people, the skills employers ask for, and whether that sector is still hiring.
- **Compare sectors.** Exposure by sector, exposure vs. hiring since 2024 (Indeed), and entry-level vs. senior postings.
- **Check a job posting.** Paste any posting. A quick estimate from the most similar postings works right away; a full task-by-task analysis runs if a `GROQ_API_KEY` is set in the app's secrets.
- **How reliable is this?** Prompt stability, hand-label checks, a Random Forest baseline, and the writing-style check.
- **About.** How labels work, how AI mentions have grown since our data, and the limits.

## How a posting is labeled

An LLM (`gpt-oss-120b` on Groq) lists the job's 3 to 6 main tasks and rates each one: *AI can do it*, *AI can help*, or *needs a person*. A fixed rule, not the model, turns the ratings into a label:

| Rule, checked in order | Label |
|---|---|
| Half or more of the tasks need a person | Resistant |
| Half or more of the tasks AI can do | Exposed |
| Everything else | Augmented |

The **AI exposure score** is the share of tasks AI can do plus half of the tasks it can help with, shown from 0 to 100.

## Data

- 300 random postings from Kaggle, [LinkedIn Job Postings (2023–2024)](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) (listed April 2024).
- Indeed Hiring Lab [AI Tracker](https://github.com/hiring-lab/ai-tracker) and [Job Postings Index by sector](https://github.com/hiring-lab/job_postings_tracker), CC BY 4.0.

## Files

- `app.py`: the Streamlit app
- `.streamlit/config.toml`: theme
- `app_data/`: files written by our pipeline notebook (labeled postings, sector and experience-level summaries, Indeed AI share, build info with the prompt, reliability checks)
- `requirements.txt`

## Limits

- **Selection:** postings only show jobs that are still being hired, so roles AI already reduced may be missing.
- **AI-written postings:** labels come from tasks, not wording, and AI in the job duties is counted separately from AI in company boilerplate.
- **Snapshot:** labels reflect April 2024 postings; the build date is shown in the app.
- **Sample size:** 300 postings, so small groups are rough; the app warns when a group is small.

Team: Muhammad, Morris, Daniel, Brian.
