# Demo script (2 minutes)

Before recording: run `uv run streamlit run app/streamlit_app.py`, ask the three questions once
so the models are loaded, then refresh the page. Trim long waits in editing. Screen at 1080p,
browser zoom 110 %. Show only the free sources: never put SOLAS or other licensed text on screen.

| Time | On screen | Say |
|---|---|---|
| 0:00-0:15 | App title, Ask tab | "A superintendent needs an answer they can defend in an audit, not one that just sounds right. I'm a Hellenic Navy officer moving into shipping digitalization, and I built this to answer from regulations with a citation for every claim." |
| 0:15-0:40 | Click the Greek BDN example. Open the first citation; the sentence is highlighted | "I ask in Greek; the documents are English. It answers in Greek, and each claim opens the exact passage. It also separates what is company procedure from what is regulation." |
| 0:40-1:00 | Click the MRV 3 000 GT example. Point at the caveat | "The citations aren't written by the AI. It refers to passages by id, the code builds the citation, and it checks each quote word for word. Amendment warnings come from metadata, so they can't be forgotten." |
| 1:00-1:15 | Click the SOLAS lifeboats example | "SOLAS isn't loaded, because it's copyrighted, so the right answer is 'not found'. Saying that is worth more than a confident guess." |
| 1:15-1:40 | Noon reports tab, sample s0r1, Extract with AI. Show the red SPEED_DISTANCE flag next to the JSON | "Same idea for noon reports. The AI transcribes and is told never to correct a value. The arithmetic is plain code: this report says 14 knots, but the distance and time give 12.5. It's a question for a person, caught the same day, not by the verifier months later." |
| 1:40-1:55 | RESULTS.md: the evaluation table | "I measured it on 55 questions: every answered question cited the right paragraph and all 10 out-of-scope questions were refused. I wrote those questions myself, so that's an upper bound, and the limitations are documented." |
| 1:55-2:00 | Repository page or closing title | "The next step is real users and real noon reports. Thanks for watching." |

Backup: if a live call is slow or fails, use a recording of the same step. The free
"Check stored values" button shows the noon report flag with no API call.
