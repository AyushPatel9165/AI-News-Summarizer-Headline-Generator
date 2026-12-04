# Evaluation Summary (20 Test Samples)

| Metric | Score |
| :--- | :---: |
| ROUGE-1 | 0.4276 |
| ROUGE-2 | 0.2112 |
| ROUGE-L | 0.3038 |
| BLEU | 0.139 |
| METEOR | None |
| BERTScore F1 | None |
| Factual Entailment (NLI) | None |
| Contradiction (NLI) | None |
| Unsupported Claims (Total) | 0 |
| Content Coverage (Ref) | 0.4031 |
| Grammar Errors (Total) | 20 |
| Avg Inference Time (sec) | 2.3454 |

## Best 5 Summaries
- **Sample 18** (ROUGE-L: 0.6667, NLI Entailment: None): The video of the struggle, which purportedly took place in Rockland this past August, appeared on YouTube earlier this month . The bears reportedly fought on August 14 in a Rockland, New Jersey neighborhood . The encounter lasts almost six and a half minutes, and as of this writing has been viewed over 23,000 times .
- **Sample 14** (ROUGE-L: 0.5091, NLI Entailment: None): A male wedding guest was shot by a stray bullet at an Egyptian ceremony . The young man, aged in his early twenties and wearing a black t-shirt with a white motif, dropped to the floor after a shot was fired into the crowd . But the shooter then carried on dancing oblivious to what happened, before members of the crowd started to intervene .
- **Sample 8** (ROUGE-L: 0.4681, NLI Entailment: None): The NYPD procured two pairs of Google Glass specs, the experimental head-mounted computers . The technology feeds information directly to the eye-line of the wearer, potentially saving officers time from having to stop what they're doing in order to reach for a radio, smartphone, tablet or computer . The devices are already being used in other areas of public safety .
- **Sample 4** (ROUGE-L: 0.4, NLI Entailment: None): Ray Hadley called Mike Carlton a 'dog' and a 'grub' and threatened to 'put one on his chin' The shock-jock was responding to Mr Carlton's earlier tweet in which he had alluded to Hadley being a 'wife beater' after hearing of his support for the singlets . 'Funny to hear Ray 'Boofhead' Hadley ranting about that Woolies patriotic singlet' Carlton tweeted after hearing Hadley defending the garments on Tuesday .
- **Sample 5** (ROUGE-L: 0.3472, NLI Entailment: None): Dreadnoughtus schrani, seven times bigger than T-Rex, is also the most complete skeleton ever found of its type, with more than 70 per cent of its bones - excluding the head . The new supermassive dinosaur belongs to a group of large plant eaters known as titanosaurs .

## Worst 5 Summaries (Error Analysis)
- **Sample 2** (ROUGE-L: 0.2095, NLI Entailment: None, Unsupported Claims: 0): NEW: Police are working with other local, state and nationwide law enforcement officials to try to piece together what happened at Alvarado Park . NEW: The boy's name is unknown, though the community has dubbed him "Baby Justice" or "Baby Angel" Nobody in the area has claimed his body and nobody has reported a child of his age missing .
- **Sample 19** (ROUGE-L: 0.2059, NLI Entailment: None, Unsupported Claims: 0): The video was shot on Route 68 near the Clarion Mall in Clarion, Pennsylvania . The temperature on the road was -13 degrees with s -19 degrees windchill . The cameraman, Jake Bauer, said: 'It was nearly impossible to see the roadway'
- **Sample 0** (ROUGE-L: 0.2, NLI Entailment: None, Unsupported Claims: 0): Adel Taarabt has been left out of Harry Redknapp’s pre season squad . The 25-year-old Morocco playmaker spent time with Fulham and Milan during the last campaign . But neither would be willing to take the former Football League Player of the Year on a permanent move .
- **Sample 12** (ROUGE-L: 0.1818, NLI Entailment: None, Unsupported Claims: 0): NEW: Two of the bombs exploded at a checkpoint near Baghdad's international airport . NEW: Al Qaeda in Iraq has claimed responsibility for many attacks in recent months . The attacks took place in at least six provinces: Baghdad, Anbar, Babel, Kirkuk, Salaheddin Diyala, Nasriya .
- **Sample 13** (ROUGE-L: 0.0909, NLI Entailment: None, Unsupported Claims: 0): U.S. Rep. Ed Royce: "It's my understanding that it is al Qaeda linked, alright, and the threat emanates in the Middle East and in Central Asia"

## Limitations & Accuracy Notes
- ROUGE, BLEU, METEOR, and BERTScore measure n-gram or semantic overlap, NOT factual accuracy.
- NLI scores provide evidence of semantic support against matched article chunks, not guaranteed truth.
- Grammar checking uses a deterministic rule-based checker (LanguageTool Java server not required).
- QA verification enabled: False. Headline evaluation ran on first 5 samples to respect Gemini API limits.