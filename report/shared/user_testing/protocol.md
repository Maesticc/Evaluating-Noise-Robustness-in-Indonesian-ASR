# User testing protocol (Speech Recognition course)

Proposal from the app side, to complete the draft in the README (consent and anonymization rules there apply
unchanged). Covers what the SR form asks for in sections 6-9: at least 5 real target users, realistic tasks,
observation, feedback, and results that are linked to the technical evaluation.

## Target users

Students (*mahasiswa*) and pupils (*siswa*) who follow spoken explanations in class and want a live transcript
to keep up and review the material afterwards. Classrooms are often noisy, which links the test to the noise
study in this repository.

Participants: 5 people from this group (for example 3 university students and 2 high-school pupils), listed
only as `P01`-`P05`. Indonesian is their first or daily language.

## Setup

- Laptop with the GPU (`.venv`, `python -m app.server`), Chrome or Edge, built-in or external microphone. Use the
  same laptop and microphone for every participant.
- Model: **Whisper** (main model of the app) for all tasks.
- Noise for T2: one classroom-noise recording (people talking, chairs), played from a phone placed about 1 m
  from the laptop at the same volume for every participant. Write down the file name and the phone volume.
- Before each participant: fill in **ID peserta** (`P01` ...) in the app and choose the task in the list next
  to it. Every session is then saved as `output/realtime_sessions/<time>_<ID>_<task>_whisper_live.json`
  (not committed, see `.gitignore`).

## Procedure (about 15 minutes per participant)

1. **Introduction and consent (2 min).** Explain what the app does, what is stored (transcripts and timings,
   no audio) and that they can stop at any time. Get consent as described in the README.
2. **Warm-up (1 min).** The participant presses record, says a few sentences, and stops. Not scored.
3. **T1 - quiet room (2 min).** The participant reads the assigned text aloud while watching the live
   transcript, then stops. The observer pastes the text into **Evaluasi > Sesi live > Naskah asli**, presses
   **Pakai sesi terakhir**, then **Hitung WER / CER**. The score is written into the session file.
4. **T2 - noisy room (2 min).** Same as T1 with the second text, while the classroom noise plays.
5. **T3 - real use (3 min).** The observer plays the teacher: they read the third text aloud while the
   participant uses the app as a student would in class. Afterwards the participant answers one question from
   the transcript only (see the table below), for example "Halaman berapa yang harus dipelajari?". Record
   whether the answer is correct and how long it took. Score WER as in T1 (the observer's speech).
6. **Questionnaire (4 min).** Ratings per task and the open questions below.
7. **Short interview (1 min).** Ask about anything noted during observation.

### Text assignment

Texts are in `reading_texts.md`. Each participant reads different texts per task, so every text appears in
both the quiet and the noisy condition across participants.

| Participant | T1 (quiet) | T2 (noisy) | T3 (observer reads) | T3 question |
|---|---|---|---|---|
| P01 | A | B | C | Apa satuan gaya? |
| P02 | B | A | D | Bab berapa yang harus dibaca? |
| P03 | C | D | A | Halaman berapa yang harus dipelajari? |
| P04 | D | C | B | Di mana proklamasi dibacakan? |
| P05 | A | C | D | Apa yang dilakukan bank sentral untuk menekan inflasi? |

## Observation sheet (observer, one per participant)

| Item | T1 | T2 | T3 |
|---|---|---|---|
| Needed help to start or stop? (yes / no, what) | | | |
| Noticed the live (grey) text updating? | | | |
| Visible confusion or hesitation (what, when) | | | |
| Wrong words the participant pointed out | | | |
| Comments said aloud | | | |
| T3: answer correct? time to find it (s) | - | - | |

## Questionnaire

Per task, 1 = strongly disagree, 5 = strongly agree. These are the four dimensions of the course form
(section 8).

| Code | Statement (read to the participant in Indonesian) |
|---|---|
| `ease_of_use` | Aplikasi ini mudah digunakan. |
| `responsiveness` | Teks muncul cukup cepat saat saya berbicara. |
| `transcription_quality` | Teks yang muncul sesuai dengan yang diucapkan. |
| `overall_satisfaction` | Secara keseluruhan saya puas dan mau memakai aplikasi ini di kelas. |

Open questions (once, at the end):

1. Apa yang paling membantu dari aplikasi ini?
2. Apa yang paling mengganggu atau membingungkan?
3. Fitur apa yang kurang untuk dipakai saat belajar di kelas?
4. Dalam situasi apa Anda akan memakai aplikasi ini?

## Recording the results

- Ratings: one row per participant, task and statement in `ratings_template.csv`. That template has one rating
  column, so the statement code above goes in an extra `question` column:
  `participant_id,date,task,model,question,rating_1to5,comment`.
- WER/CER and latency: taken from the session files (`score` and `summary` fields), not typed by hand.
- Observation notes and answers to the open questions: one short file per participant, IDs only.
- Only real answers from real participants are used. No responses are filled in afterwards or generated.

## How the results feed the report

| Report part | Source |
|---|---|
| User testing data table (form section 8) | `ratings_template.csv`, mean per statement and task |
| Accuracy in real use | WER/CER per participant and task from the session files; T1 vs T2 = quiet vs noisy |
| Responsiveness | first-partial latency, update time and final latency from the session files |
| Usefulness | T3 answer correct and time to answer |
| Combined evaluation (form section 9) | compare complaints from the observation sheets and open questions with WER (which words were wrong) and latency |
