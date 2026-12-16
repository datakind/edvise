## 1.24.0 (2026-12-16)
- feat: (step 3c) select by shuffling and feature families (#416)
- feat: optimize classification threshold (#429)

## 1.23.0 (2026-12-09)
- fix: clarify features table mapping for grouped section pass and completion rate features (#421)
- feat: alias ES cohort columns for EDA charts (#423)
- feat: genai mapped eda inputs (#425)
- feat: eda derive year1 features (#426)
- feat: heatmap-endpoints (#427)
- fix: fail NSC registration when a school does not land in bronze (#428)

## 1.22.1 (2026-11-02)
- fix(genai): match boolean values to string map_values keys (#410)
- fix: skip empty group metrics during bias evaluation in model cards (#413)
- fix: use per-env GitHub secrets for NSC SFTP scopes (#414)
- fix(ci): loosen Python pin for Ubuntu 26.04 runners (#417)

## 1.22.0 (2026-10-30)
- feat(genai): update production Claude endpoints and necessary prompt changes  (#398)
- feat(pdp): register NSC deliveries as webapp batches (#402)
- feat(pdp): schedule daily NSC SFTP ingestion on dev and staging (#408)

## 1.21.0 (2026-10-23)
- feat: keep in-window part-time students when excluding training cohorts (#350)
- fix: ES model card wiring and intensity_time_limits fallback (#377)
- feat(genai): evaluate Step 2a prompts with MLflow (#380)
- feat: legacy model card bias mitigation (#391)
- docs: reword legacy model card bias mitigation as fairness adjustment (#392)
- refactor: share copied GenAI helpers (#393)
- feat: (step 1) drop identical features before VIF (#394)
- feat: drop peak COVID term features (#395)
- fix(genai): prompt updates to tighten Step 2a confidence scoring for Sonnet 5.5 model (#396)
- feat(genai): evaluate Step 2b prompts with MLflow (#397)
- feat: (step 2) drop constant features on every dtype (#399)
- fix(genai): classify disallowed source columns as illegal_column (#400)
- feat(pdp): land PDP inference inputs in gcs_uploads/{batch_id} (#401)

## 1.20.0 (2026-10-14)
- feat(es): protect optional ES demographic status fields as bias vars (#379)
- fix: align bias assessment groups with model card listing (#385)
- fix(es,pdp): accept first_term_of_year regardless of letter case (#388)

## 1.19.0 (2026-10-14)
- feat: noncore term features (#383)
- feat(es,pdp): configure whether Summer starts or ends the academic year (#384)

## 1.18.0 (2026-10-13)
- feat(automl): export H2O MOJO inference files to enable future serving and backwards version compatibility (#361)
- fix: cap PyArrow below 26 on Databricks jobs (#378)

## 1.17.2 (2026-10-08)
- fix(h2o-automl): set unseen enum levels to missing before tree SHAP (#374)

## 1.17.1 (2026-10-06)
- ci: comprehensive features table contract unit test for PDP/ES feature generation & cleanup (#357)
- fix(genai): prevent closed map_values for spelled season+year conferral dates (#370)
- fix: handle all-null columns in strip_trailing_decimal_strings (#371)

## 1.17.0 (2026-10-05)
- fix: keep training config in place during inference archival (#352)
- feat: update NA logs for columns to include "MISSING" strings (#366)
- feat: versioned inference shared job cluster (#367)
- feat: treat MISSING strings as null during cleaning (#368)
- fix: forward term_filter through PDP versioned inference launcher (#369)

## 1.16.1 (2026-09-30)
- fix: follow DB_workspace for NSC SFTP ingestion (#358)

## 1.16.0 (2026-09-29)
- refactor(genai): split SMA and IA pipeline entry points into orchestration modules for readability (#321)
- refactor(genai): consolidate job_state HITL gates behind a declarative gate table (#322)
- fix: resolve ES and GenAI batch files by tokens & consolidate batch dataset paths module  (#348)
- refactor: use shared matcher for legacy filenames (#349)
- fix: rename feature to indicator terminology in model cards (#355)
- ci(es): add Edvise schema Faker providers with shared synth helpers (#356)
- feat: prefer closest filename match & account for fuzzy matches (#359)
- feat(genai): set up new staging SA for genai pin_reference job (#360)

## 1.15.0 (2026-09-23)
- fix(genai): skip HITL for datetime parse and all-null SMA 2a sources (#334)
- ci(release-automation): sync develop via throwaway branch and block overlapping releases (#339)
- feat: add shared bronze or batch filename matcher (#347)
- feat: es versioned inference launcher (#351)

## 1.14.5 (2026-09-16)
- refactor: move schema_type.py from configs to shared (#318)
- refactor(es): feature value regex fallbacks for free-text fields (#344)

## 1.14.4 (2026-09-15)
- fix(es): map other instructional_modality dummies onto existing feature-table keys (#340)

## 1.14.3 (2026-09-14)
- fix: accept missing grades in Edvise valid_grade check (#335)

## 1.14.2 (2026-09-14)
- fix(genai): student grain HITL and academic-year range term order (#331)

## 1.14.1 (2026-09-11)
- refactor: move sftp helpers into ingestion/nsc_sftp (#317)
- fix(pdp): resolve misjoin merge key for API-validated inference inputs (#328)

## 1.14.0 (2026-09-10)
- feat(genai): model serving migration to Databricks Unity Catalog (#302)
- feat: store old inference runs under model_id/inference/archive/run_id (#312)

## 1.13.0 (2026-09-08)
- feat(genai): auto-select GenAI mapping onboard reference (#307)
- fix(pdp): pass ingested PDP inference CSVs into data_audit (#308)
- fix(genai): remove unused (any) status filter from HITL app (#309)
- refactor: share UC model-name encode/decode for decimal time limits (#313)

## 1.12.0 (2026-09-03)
- feat: parameterizing retention into year N for PDP/ES schools with default N=2 (#300)
- fix: select all NSC PDP pairs for the same calendar date (#305)
- fix: drop first-term snapshots only at first-term checkpoints (#306)

## 1.11.0 (2026-09-01)
- feat(pdp): Convert PDP ingestion notebooks into DAB (#272)
- feat(genai): load SMA few-shot from pinned references/current instead of active (#296)
- feat: sample features_with_most_impact to 4k students (#301)

## 1.10.0 (2026-08-27)
- feat(genai): mapping reference pin infrastructure (#276)
- ci(release): infer release bump from conventional PR titles (#289)
- fix: surface original exceptions from versioned inference launcher (#293)
- fix: versioned inference config discovery (#297)

## 1.9.3 (2026-08-25)
- fix(legacy): setting predict keyword to be batch-scoped & allowing multiple keywords (#290)
- fix: replace "." with "d" to allow for unity catalog model name with decimals (#291)

## 1.9.2 (2026-08-24)
- feat: improving inference output results (#281)
- fix(es): map ES dummy suffixes onto existing PDP features-table keys (#286)

## 1.9.1 (2026-08-13)
- fix(genai): SMA join alias resolution and Pass 1 column_aliases (#269)
- fix(genai): re-validate SMA manifest after refinement Pass 1 (#270)
- fix: treat summer cohorts as end-year for retention max cutoff (#274)
- feat: removing redundant features from model (#280)
- feat: making grades nullable for edvise schools (#282)
- fix: default retention max_academic_year to infer (#283)

## 1.9.0 (2026-08-10)
- refactor(dataio): split PDP course load/prepare; try date formats in-memory (#266)
- feat: model prep target assoc logs (#273)
- feat: fixing missing flag features getting double counted in model card (#275)

## 1.8.1 (2026-08-04)
- feat(legacy): add batch GCS ingest task to legacy inference pipeline (#239)
- feat(genai): enable Anthropic prompt caching in SMA refinement (#261)
- fix: remove stray versioned-inference line from 1.7.2 changelog section (#264)
- feat(genai): enable IA prompt caching for grain inference + term normalization (#265)
- fix(validation): adding thresholds for missingness that are hard blockers during inference (#267)

## 1.8.0 (2026-08-04)
- feat: improve ES/genAI data audit logging parity with PDP (#254)
- feat(pdp): section-aware PDP course duplicate cleaning (#255)
- fix(genai): flag exact-duplicate SMA Pass 2 TERMINAL HITL options (#256)
- fix(legacy): avoid advisor-output table collision for legacy multi-model institutions (#258)
- refactor: versioned inference pipeline (#260)

## 1.7.2 (2026-07-28)
- fix(genai): auto-sort non-chronological season_map in term HITL UI (#237)
- docs: move CLAUDE.md content to AGENTS.md (#247)
- fix: pin CI service principal CAN_MANAGE on GenAI HITL app permissions (#248)
- fix: make DK_CC_EMAIL optional for inference/training kickoff emails (#251)

## 1.7.1 (2026-07-27)
- docs: update README.md (#225)
- fix(genai): wire materialized SMA transform hooks into field executor (#243)
- docs: add CLAUDE.md (#244)

## 1.7.0 (2026-07-27)
- feat: inference pipeline version compatibility for PDP schools (#231)

## 1.6.0 (2026-07-23)
- fix: ensure imputed values display as "MISSING" in inference & advisor outputs (#221)
- fix(genai): set SMA grain resolution task as Claude Haiku's (#234)
- feat(genai): add Manifest Explorer page to HITL Streamlit app (#236)
- fix: require opposite core terms for graduation label eligibility (#238)
- fix(genai): allow rewriting rationale on manifest mapping overrides (#240)

## 1.5.3 (2026-07-17)
- fix: round ROC table scores and thresholds consistently (#223)

## 1.5.2 (2026-07-17)
- fix: allow for custom graduation outcome descriptions in legacy model cards (#226)
- fix(genai): enforce term year_semantics HITL coverage using ValidationError with LLM retry (#227)
- fix(release-automation): create one trigger for all deploy actions in our automated release process (#228)

## 1.5.1 (2026-07-16)
- fix(release-automation): patch dispatch of Finish Release step in release integration action (#218)
- fix: adding level 9 courses to features table (#219)
- fix: cap incomplete feature threshold at 20 percent (#220)

## 1.5.0 (2026-07-15)
- fix(release-automation): dispatch Finish Release from release CI (#213)
- feat(genai): add post-gate SMA manifest mapping overrides (#214)
- fix(genai): SMA prompt improvements with program type vs major column discrimination (#215)
- fix: coerce both ES course credit columns to Float64 (#217)

## 1.4.8 (2026-07-14)
- fix: finish-release gh checkout + Start Release CI dispatch (#212)

## 1.4.7 (2026-07-09)
- fix(genai): ensure prompt asks for term year semantics HITL with hook generation (#205)

## 1.4.6 (2026-07-09)
- fix: ensuring we have LLM retry for Haiku model during column roles task (#200)
- feat(release-automation): patch-gated release CI and fix finish-release PR creation (#201)
- fix(genai): adding edge case & smarter fallback options for Haiku/column roles agent in prompt (#204)

## 1.4.5 (2026-07-08)
- fix(genai): adding in year_semantics into Term Config (#199)

## 1.4.4 (2026-07-07)
- fix: removing edvise dependency from genai HITL app due to deployment issue on databricks (#198)

## 1.4.3 (2026-07-07)
- feat: add numeric KS drift detection logging to shared H2O inference pipeline (#197)

## 1.4.2 (2026-07-01)
- fix(genai): ensure execution cleaning applies frozen dtypes before dedupe (#196)

## 1.4.1 (2026-07-01)
- fix(genai): ensure transform hook is not generated on unmapped fields & term hook is utilized only on one source column  (#193)
- fix: dropping academic term and cohort term during feature cleanup (#194)
- fix: import error in sync validated to bronze job (#195)

## 1.4.0 (2026-06-29)
- fix: es letter grade feature generation (#160)
- feat(es): batch GCS data ingestion in ES inference pipeline (#186)
- feat: wiring in batch ingestion for genai execution in ES inference pipeline (#187)
- fix(es): add term_degree features to features_table.toml (#188)
- fix(genai): default December month codes to Fall instead of Winter (#189)
- fix(integration): match all models in synthetic gold schema during integration test and weekly cleanup (#190)
- feat(integration): extending PDP integration tests to ES training & GenAI/ES inference pipelines (#191)
- feat: mapping unknown values in pell status to "N"  (#192)

## 1.3.0 (2026-06-25)
- feat(genai): setup active registry update during genAI execution for ES inference (#176)
- feat: connect genai execution into es inference (#179)
- fix: renaming `batch_id` parameter for better clarity during async GCS to bronze volume job for non-PDP schools (#182)
- fix: ES program-of-study mapping and gate features on CIP format (#183)
- fix: always mapping to fixed values for model name suffixes instead of the inst-specific values (#184)
- feat: adding output publish task to ES inference pipeline (#185)

## 1.2.4 (2026-06-24)
- fix(legacy): derive legacy retention model card outcome from target config (#173)
- fix(es): add H2OESModelCard for Edvise reporting instead of falling back to H2OPDPModelCard (#174)
- fix(es): split ES pipelines into dedicated Databricks bundle (#175)
- fix: update student certificate feature names to match pdp_features_table (#177)
- feat: allowing model naming compatibility with edvise schema schools (#178)
- fix(es): resolve ES term program features during feature generation (#180)
- feat: exclude students linked to training cohorts during inference (#181)

## 1.2.3 (2026-06-23)
- fix: target functionality logic for schools with 4 terms (#137)
- fix(genai): validate term hook groups at HITL emit time (#166)
- feat(genai): semantic grain profiling to improve grain inference reliability & duplicate transparency (#169)
- fix(es): ensure edvise raw features have feature table mapping (#172)

## 1.2.2 (2026-06-18)
- fix(legacy): setting up staging SA in preprocessing & postprocessing scripts (#168)
- fix: systemic optional-column guards for ES feature generation (#170)

## 1.2.1 (2026-06-16)
- fix: calendar year codes inferred as datetime during cleaning (#165)

## 1.2.0 (2026-06-15)
- feat: adding training & inference jobs for legacy schools for webapp compatibility (#96)
- refactor: simplify and refine SMA transformation HITL  (#155)
- fix: load ES project config in training_h2o when schema_type is edvise (#156)
- fix: wire optional UC dataio converters into ES data audit (#157)
- fix: genai mapping staging deploy git source (#158)
- fix: allowing SMA to have less than 3 options for HITL from prompt guidance (#161)
- refactor: refining genai config and including template (#162)
- fix: resolve package-relative features table path in training validation (#164)

## 1.1.0 (2026-05-29)
- feat: genai mapping hitl dashboard, production scripts/DABs, prompt improvements & grain resolution  (#150)
- feat: config toggle for GenAI parquets vs bronze raw CSV in data_audit (#154)

## 1.0.0 (2026-05-27)
- feat: genai edvise core mapping logic; identity agent, schema mapping agent, and hitl defined, implemented, and tested (#128)
- feat: copy validated/ GCS objects to institution bronze (Databricks job) (#145)
- feat: add edvise schema training pipeline and refactor pdp pipeline to be more generalizable (#147)
- docs: remove local community health files to inherit from org-wide .github (#149)
- feat: es inference pipeline .yml setup (#152)
- feat: create edvise inference tasks (#153)

## 0.2.1 (2026-05-07)
- fix: expanding feature name for hybrid courses feature (#131)
- fix: metadata dashboard deployment (#132)
- fix: classify gateway course level by first digit, not 200 threshold (#133)
- fix: model naming convention (#135)
- fix: bump weasyprint and pydyf due to datadog callout (#136)
- fix: EdaSummary: normalize Pell recipient counts (Y/YES vs No) in `pell_recipient_status` (#138)
- feat: change shape of EdaSummary's enrollment_type_by_intensity to in… (#139)

## 0.2.0 (2026-04-02)
- feat: custom data assessment template (#87)
- feat: add Pandera schemas for ES raw cohort and course (#110)
- feat: enrich metadata tables (#118)
- fix: CVE-2024-52338 bump pyarrow to >=17.0.0 in deps and PDP training pipeline (#123)
- feat: add missing flag for no numeric grades submitted, remove unused checkpoints, use term program of study instead of cohort file program of study year 1/term 1 data, add more loggers to audit (#124)
- feat: change deduping functionality (#125)
- fix: databricks directory issues (#126)
- feat: add program of study to model card glossary (#127)
- feat: metadata dashboard (#129)

## 0.1.12 (2026-03-06)
- feat: adding run_id subfolder in output path (#78)
- fix: select inference terms for students meeting checkpoint in desired terms instead of cohorts (#105)
- feat: added automated ingestion workflow (#113)
- fix: tighten EDA pell status null handling (#114)
- feat: custom classification threshold functionality for training, inference, and model cards  (#115)
- feat: model card glossary & methodology section updates (#117)
- fix: EDA course enrollments by academic year/term, simplify tests, skip unknown values (#119)
- fix: move term filter into inference prep script (#121)
- fix: include UNKNOWN degree types (#122)

## 0.1.11 (2026-02-20)
- fix: modifying target functions to include an additional eligible term during training  (#98)
- feat: create EDASummary class (#99)
- feat: Add term_filter job param to PDP inference pipeline (#100)
- fix: configure parameters in deploy.yml to dev target and avoid webhook error (#101)
- feat: adding enrollment intensity percents to data audit (#102)
- feat: standardizing PDP model names for better readability in webapp (#103)
- feat: allowing for more flexibility across custom cleaning functions for edvise schema & current custom schools (#104)
- feat: add cohorts selected for training into the config (#106)
- feat: improving handle dupes func (#107)
- feat: improving validate credit consistency function (#108)
- fix: lower case model name in configs for UC consistency (#109)
- fix: eda term and course data (#111)
- fix: PDP model names in integration test parameters (#112)

## 0.1.10 (2026-02-02)
- feat: adding slack notifications for training/inference pipelines failures on staging & dev (#51)
- feat: automate releases (#84)
- feat: adding bias variable check to data audit (#86)
- feat: adding custom school functions to repo (#88)
- feat: Add `get_institution_id_by_name` helper function to retrieve institution ID by name (#90)
- fix: preserve pandas nullable dtypes pre-modeling; fix boolean classification post-modeling (#92)
- fix: remove framework field and dataio with sklearn models; standardize on h2o model loading (#93)
- refactor: refining ModelCard classes (#94)

## 0.1.9 (2025-01-20)
- fix: import error in inference script from validation module 
- fix: fetching latest commit from develop for health check 
- feat: adding PDP pipeline high-level validation and sanity checks 
- feat: update pipeline version during training
- fix: email indents 
- fix: cleanup schedule 
- refactor: remove sklearn modeling 
- feat: model card revision 

## 0.1.8 (2025-12-11)
- fix: adding exclude_frameworks into training script 
- fix: dtype overrides in custom cleaning module
- fix: indent issue in the case of no duplicated cols 
- feat: added printing enrollment type to data audit EDA 

## 0.1.7 (2025-12-02)
- fix: support distribution bug 
- feat: adding 3 functions for custom school data audits 
- feat: additional data loggers and enhancements, reducing gateway course limit from 25 to 10 
- fix: rewording webapp emails
- feat: added DFWI and consistency check functions 
- feat: custom cleaning module
- feat: adding action-semantic-pull-request into style.yml
- feat: setting up integration CICD actions 

## 0.1.6 (2025-10-28)

- Added saving of log files in catalog throughout training & inference pipelines.
- Log files are now separated by job folder for easier tracking.
- Refactored log saving code so it's less redundant.
- Gateway course automation has an extra safety check to see if any upper-level courses were mistakenly referred as gateway.
- Custom processing code was added in appropriate modules for our custom school refactoring effort.

## 0.1.5 (2025-10-15)

- Saving logging files for data audit, ckpt, and model prep from pipeline in run folders under silver vol
- Added model calibration in h2o as a toggle to improve recall when models underpredict
- Dropping nfolds down to 3 if we have a very large amount of data to train for h2o
- Edited the credits_earned target to checkpoint arg and moved the checkpoint step to be ahead of targets

## 0.1.4 (2025-09-29)

- Update file paths to store all run files into a folder named with the model number

## 0.1.3 (2025-09-27)

- Added sklearn inference to pipeline
- Added reading model type from config
- Added version number and inference cohort to configs

## 0.1.2 (2025-09-19)

- Enhanced EDA with logging 
- Added overfit score

## 0.1.1 (2025-09-15)

- Update pyproject

## 0.1.0 (2025-09-15)

- Initial release of edvise repo 
- Includes PDP code broken into components
- Includes scripts for running PDP from ingestion through inference 
- Includes Databricks DAB workflows set up for running the scripts for PDP
- Includes h2o code for training models and running inference 
