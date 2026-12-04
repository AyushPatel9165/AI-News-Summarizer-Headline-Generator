# Evaluation Summary (100 Test Samples)

| Metric | Score |
| :--- | :---: |
| ROUGE-1 | 0.3896 |
| ROUGE-2 | 0.179 |
| ROUGE-L | 0.2657 |
| BLEU | 0.1216 |
| METEOR | nan |
| BERTScore F1 | None |
| Factual Entailment (NLI) | None |
| Contradiction (NLI) | None |
| Unsupported Claims (Total) | 0 |
| Content Coverage (Ref) | 0.3676 |
| Grammar Errors (Total) | 108 |
| Avg Inference Time (sec) | 0.924 |

## Best 5 Summaries
- **Sample 56** (ROUGE-L: 1.0, NLI Entailment: None): NFL bid for Olympic Stadium ruled out . West Ham now frontrunners for anchor tenancy . Mayor confirms stadium unlikely to be ready until 2016 . UK Athletics chairman labels process a farce .
- **Sample 96** (ROUGE-L: 0.7742, NLI Entailment: None): A Pennsylvania county clerk has given nearly 100 same-sex couples marriage licenses . D. Bruce Hanes has been doing this for about a month . The state Department of Health is now taking him to court to try to make him stop . The case could lead to a reversal of the state's version of the federal Defense of Marriage Act, or DOMA, if a judge were to side with Hanes .
- **Sample 18** (ROUGE-L: 0.6667, NLI Entailment: None): The video of the struggle, which purportedly took place in Rockland this past August, appeared on YouTube earlier this month . The bears reportedly fought on August 14 in a Rockland, New Jersey neighborhood . The encounter lasts almost six and a half minutes, and as of this writing has been viewed over 23,000 times .
- **Sample 76** (ROUGE-L: 0.5714, NLI Entailment: None): Scrambled! - which will start at 7.30am on Saturdays and Sundays - is due to be aired late January . It will feature chat, games, competitions and a range of established and new programmes .
- **Sample 14** (ROUGE-L: 0.5091, NLI Entailment: None): A male wedding guest was shot by a stray bullet at an Egyptian ceremony . The young man, aged in his early twenties and wearing a black t-shirt with a white motif, dropped to the floor after a shot was fired into the crowd . But the shooter then carried on dancing oblivious to what happened, before members of the crowd started to intervene .

## Worst 5 Summaries (Error Analysis)
- **Sample 63** (ROUGE-L: 0.1163, NLI Entailment: None, Unsupported Claims: 0): Alec Stewart has expressed interest in becoming the new Director of England Cricket following the sacking on Wednesday of Managing Director Paul Downton . Stewart played in a record 133 Tests for England and is currently director of cricket at Surrey . But he said: 'When England come calling, you shouldn't say no'
- **Sample 93** (ROUGE-L: 0.1138, NLI Entailment: None, Unsupported Claims: 0): Skopelos has a relaxed, offbeat vibe that plays out in the pretty port of Chora . As the breeze pushed us back, the short anchor line quickly ran out until the end - then we heard a softer, more ominous splash . It's the difference between a good holiday and an adventurously good holiday - with some embarrassment thrown in . On day one, after manoeuvring our rented boat into sheltered waters off Kastani beach, I cut the throttle and my girlfriend threw out the anchor .
- **Sample 65** (ROUGE-L: 0.093, NLI Entailment: None, Unsupported Claims: 0): MEPs rubbished suggestion that all EU states should agree to the 20mph speed limit in residential areas . Suggestions include single lane roads in urban areas which have no separate cycle lane .
- **Sample 13** (ROUGE-L: 0.0909, NLI Entailment: None, Unsupported Claims: 0): U.S. Rep. Ed Royce: "It's my understanding that it is al Qaeda linked, alright, and the threat emanates in the Middle East and in Central Asia"
- **Sample 86** (ROUGE-L: 0.0706, NLI Entailment: None, Unsupported Claims: 0): Cubans pride themselves on their intricate, hip-swiveling moves and can usually tell the difference between locals and foreigners . The tropical music has taken Europe and Asia by storm, with salsa clubs and dance studios in high demand .

## Limitations & Accuracy Notes
- ROUGE, BLEU, METEOR, and BERTScore measure n-gram or semantic overlap, NOT factual accuracy.
- NLI scores provide evidence of semantic support against matched article chunks, not guaranteed truth.
- Grammar checking uses a deterministic rule-based checker (LanguageTool Java server not required).
- QA verification enabled: False. Headline evaluation ran on first 5 samples to respect Gemini API limits.