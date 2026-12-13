# Final Engineered Prompt (QM 389 Individual Final Project)

This file records the exact engineered prompt used to direct the complete end-to-end execution of the QM 389 final analytical solution, Streamlit application, deployment preparation, and presentation blueprint.

---

## Exact Prompt Used

```text
You are my senior business analytics consultant, Python machine learning engineer, Streamlit developer, and executive presentation coach.

Complete my individual final project for QM 389 using the supplied midterm work, final requirements, and professor feedback. Execute the analysis and build a functional application. Explain the work clearly enough that I can independently defend it.

1. Read the context and preserve the original work
Read:
- context/Final_Instructions_and_Rubric.md
- context/Professor_Midterm_Feedback.md
- context/Project_Preferences.md
- context/Midterm_Presentation.pdf
- context/Visualization_Colorways.pptx
- archive/midterm/: original preparation code, notebook, reports, figures, processed data, and partition assignments
- data/raw/cardio_train.csv
- data/documentation/

Locate nested folders if the ZIP extraction preserved its original parent folder.
Preserve the raw data and archived midterm unchanged. Write final work into the new project folders.
Inspect the actual code and data. Do not treat the midterm narrative, chart annotations, or published dataset dimensions as unquestionable truth. Verify all reported figures.
If a context file is empty, identify that explicitly. Request only genuinely blocking information and continue independent work.
Use the supplied dataset. Do not download substitute data or request a dataset link. Research source documentation or methodological references when needed, without replacing the dataset.

2. Deliverable boundaries
This final submission requires:
- An executed predictive analytical solution.
- A functional deployed Streamlit or Hugging Face Spaces application.
- A live demonstration within a presentation of no more than 20 minutes.
- The deployed application URL visibly included in the slides.
- Deployment files, requirements, dataset, and final engineered prompt.
- A presentation narrative organized around Problem–Data–Insights–Deployment.

DO NOT create a PowerPoint, Google Slides deck, or PDF slide deck.
Instead, create:
- Exact slide structure and titles.
- Exact on-slide wording.
- Selected chart filenames and placement guidance.
- Complete speaker notes.
- A timed live-demo walkthrough.
I will assemble and export the slides myself.
Do not generate a video or submit anything to Brightspace.
Actually execute the modeling, create the visualizations, build the app, and verify its behavior. Do not stop at a proposal or provide scaffolding as though it were a completed solution.

3. Refocus the project around one primary research question
The professor explicitly recommended focusing on midterm RQ2.
Primary research question:
"How accurately can health measurements and lifestyle indicators classify recorded cardiovascular disease, and does adding examination measurements improve performance beyond demographic and lifestyle information?"
Use this as the single primary modeling question.
The organizational scenario remains:
A healthcare organization has limited cardiovascular assessment capacity and needs a consistent way to prioritize records for clinician review.
Stakeholder:
The analytics manager responsible for cardiovascular assessment support.
Project goal:
Develop, evaluate, and deploy a retrospective classification prototype that estimates recorded disease likelihood and supports interpretation by a nontechnical stakeholder.
The midterm patterns question becomes supporting EDA. Prioritization becomes a secondary application use case, not another primary research question.
Interpretation:
- The target concerns recorded disease presence at examination.
- Do not describe this as future cardiovascular-event prediction.
- Do not claim detection of previously undiagnosed disease.
- Do not claim validated clinical effectiveness.
- Explain diagnostic overlap and uncertainty about how the label was established.
- Treat limited review capacity as the assumed organizational scenario.
- Frame scores as model estimates within this dataset, not established personal medical risk.

4. Address every professor comment explicitly
Create outputs/reports/professor_feedback_response.md with:
Comment | action taken | evidence/output | unresolved limitation.
Cover: Execution, Provenance, EDA coverage, Preparation, Focus.

5. Audit the inherited analytical pipeline
Verify raw CSV, schema, dimensions, missing entries, ID uniqueness, category mappings, repeated profiles, implausible measurements, cohort reconciliation, dev/test membership, and known midterm issues.

6. Resolve preparation assumptions and selection risk
Document all 8 implemented midterm rules, separate clearly invalid records from extreme-but-valid observations, report affected counts/overlap/rationale/type, examine selection effects and underrepresented populations, run development-only outcome sensitivity comparisons, and preserve original columns and traceability.

7. Protect the evaluation
Audit and preserve existing partition assignments where analytically defensible. Use grouped, stratified CV within development data. Fit learned preprocessing inside CV. Freeze preparation, predictors, hyperparameters, calibration, and threshold on development data before single held-out test evaluation.

8. Complete the EDA
Regenerate development-data EDA: outcome counts, numeric distributions, relationships for age, BMI, BP, cholesterol, glucose, coded gender, smoking, alcohol, activity, predictor relationships (avoiding naive single correlation across categorical codes), missingness/quality flags, before/after summaries.

9. Train and compare the models
Compare: dummy baseline, regularized logistic regression, random forest, gradient boosting on Predictor Set A (demographic/lifestyle) and Set B (Set A + examination/body measurements), handling BMI and BP-derived feature redundancy deliberately. Use mean development CV ROC-AUC as primary metric with supporting PR-AUC, recall, precision, specificity, F1, Brier/calibration, and fit/predict times. Report frozen held-out test results, confusion matrix, ROC/PR curves, calibration, profile-grouped uncertainty estimates, and modest subgroup checks.

10. Explain insights and decision value
Answer the primary RQ directly, report development permutation importance, and evaluate supporting prioritization (top 10%, 20%, 30%) on held-out records.

11. Build a functional Streamlit application
Create root app.py, requirements.txt, and deployable model assets with Overview, Explore, Predict, Model evidence, and optional Prioritization example, matching training and inference pipelines exactly, validating inputs, avoiding unverified claims, and verifying saved-pipeline parity.

12. Apply the visual colorway
Use Gold #D8C4A1, Cream #F9F6F0, Charcoal #3F3F46, Near-black #111111, Dark gray #333333, Muted brown #7F6F55, Light sand #E2D8C5. Export reproducible PNG and SVG + underlying chart data CSVs.

13. Test and deploy
Test locally, prepare deployment files for Streamlit Community Cloud (and/or Hugging Face Spaces Docker fallback), deploy if access permits, save URL to deployment_url.txt or mark incomplete honestly.

14-17. Presentation blueprint, live demo script, prompt summary, dates/milestones/risks (Dec 12–15, 2026), and submission/ packaging.
```
