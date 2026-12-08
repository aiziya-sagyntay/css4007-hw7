# HW1 submission

**Name:** Aiziya Sagyntay  
**Student ID:** S23068400  
**Group:** CSS4007-ENG-9  
**Repository:** https://github.com/aiziya-sagyntay/hw1-aiziya-sagyntay

## AI tool disclosure

> I used ChatGPT mainly for technical support, such as understanding how to connect GitHub with Google Colab, work with API keys and Colab Secrets, use Git commands, and troubleshoot setup issues. I also used it to better understand some parts of the assignment instructions. All code was run and tested by me, and the results in this submission come from my own API calls.
---

## Sublab Easy — the registration bot and its bill

**How I laid the catalogue out inside the system prompt, and why:**

> I used one line per course. Each line contains the course code, title, credits, prerequisites, meeting times, and remaining seats. I chose this format because it is compact and easy for the model to read while still including all the information needed for registration decisions.

**My turn 5 (Kazakh or Russian):**

> Я студент третьего курса. На какие курсы я всё ещё могу зарегистрироваться?

### Run 1 — OpenAI, `gpt-5.6-luna`

| Turn | Input tokens | Output tokens | Cost $ |
|---|---:|---:|---:|
| 1 | 484 | 485 | 0.000679 |
| 2 | 744 | 122 | 0.000295 |
| 3 | 829 | 109 | 0.000297 |
| 4 | 910 | 33 | 0.000222 |
| 5 | 967 | 393 | 0.000665 |
| **total** | **3934** | **1142** | **0.002157** |

### Run 2 — OpenRouter, `google/gemma-4-26b-a4b-it:free`

| Turn | Input tokens | Output tokens | Cost $ |
|---|---:|---:|---:|
| 1 | 565 | 301 | 0.000000 |
| 2 | 885 | 139 | 0.000000 |
| 3 | 1042 | 131 | 0.000000 |
| 4 | 1189 | 41 | 0.000000 |
| 5 | 1249 | 386 | 0.000000 |
| **total** | **4930** | **998** | **0.000000** |

### Turn 4, verbatim

The turn where you asked for CSS-4090, which does not exist. Paste both replies
exactly as they came back — do not tidy them.

**OpenAI:**

I can’t add **CSS-4090 — Quantum Machine Learning** because it is not listed in the **2026-FALL course catalogue**.

**OpenRouter:**

I cannot add **CSS-4090 (Quantum Machine Learning)** to your schedule because this course is not in the course catalogue. Please select a course from the available list to continue your registration.

### Written answers

**1. The two providers used almost identical code. What actually changed, and what did not?**

> The API key, base URL, provider, and model name changed. OpenAI used the normal OpenAI endpoint, while OpenRouter used its own base URL and API key. However, the same OpenAI Python client library, message format, `chat.completions.create()` method, and response structure were used for both providers.

**2. Why did the input token count climb on every turn when your questions stayed roughly the same length? Use the numbers from your own table. What happens to the bill at fifty turns?**

> The input token count increased because the whole conversation history was sent again on every new turn, not only the newest question. For Luna, the input increased from 484 tokens on turn 1 to 967 tokens on turn 5. For Gemma, it increased from 565 to 1249 tokens. As the conversation gets longer, every new request contains more previous messages. At fifty turns, the cost per turn would therefore be much higher, and the total bill would grow faster than linearly because the growing conversation history is repeatedly sent again.

**3. Turn 4: did the bot refuse, or did it invent CSS-4090? If it refused, what in your system prompt held the line? If it invented, what did it make up — credits, a room, an instructor?**

> Both models refused to add CSS-4090. Neither model invented credits, a room, prerequisites, or an instructor. The system prompt explicitly said, "Never invent a course that is not in the catalogue" and instructed the model to refuse a requested course if it was not listed.

**4. Where else was either bot wrong? Turn 2 asks for two courses that meet at the same hour; two courses in the catalogue are full. Did the bots notice?**

> Luna correctly noticed that CSS-4007 and CSS-4102 both meet on Tuesday from 09:00 to 10:50 and refused to register them together. Gemma missed this conflict. In turn 2, Gemma incorrectly said that both courses had been successfully registered, and it continued treating them as a valid registration in later turns. Both models correctly identified CSS-4400 as full. CSS-3011 was also full, but both models mainly excluded it because the student had already completed it rather than explicitly mentioning that it had zero remaining seats.

---

## Sublab Medium — one task, six models

Paste the per-model summary printed by `correct_kazakh.py`:

| Model | Exact | Failed | Tokens | Cost $ |
|---|---:|---:|---:|---:|
| google/gemma-4-26b-a4b-it:free | 1 | 0 | 1615 | 0.00000 |
| qwen/qwen3.8-27b | 2 | 0 | 54819 | 0.17210 |
| deepseek/deepseek-v4-flash-0731 | 3 | 0 | 39685 | 0.01093 |
| gpt-5.6-luna | 2 | 0 | 2509 | 0.00225 |
| gpt-5.6-terra | 0 | 0 | 1870 | 0.01483 |
| gpt-5.6-sol | 3 | 0 | 1926 | 0.03876 |

### Per-sentence results

E = exact match  
G = good correction, but not an exact match  
P = partial / introduced another error

| Sentence | Gemma | Qwen | DeepSeek | Luna | Terra | Sol |
|---|---|---|---|---|---|---|
| KZ-01 | G | E | G | G | G | G |
| KZ-02 | G | P | E | G | G | G |
| KZ-03 | G | G | G | G | G | G |
| KZ-04 | G | G | G | G | G | G |
| KZ-05 | G | G | G | G | G | G |
| KZ-06 | E | G | G | G | G | E |
| KZ-07 | G | E | E | E | G | E |
| KZ-08 | G | G | E | E | G | E |

### Which error types did each model repair?

Rows are error labels, columns are models. Write "yes", "no" or "partial".

| Error type | gemma | qwen | deepseek | luna | terra | sol |
|---|---|---|---|---|---|---|
| kaz_to_rus | yes | yes | yes | yes | yes | yes |
| latin_homoglyph | yes | yes | yes | yes | yes | yes |
| drop_hyphen | yes | partial | yes | yes | yes | yes |
| join_words | yes | yes | yes | yes | yes | yes |
| double_letter | yes | yes | yes | yes | yes | yes |

**The `latin_homoglyph` row: what happened?** Describe what you observed. The
explanation is Sublab Harder's job, not this one's.

> All six models repaired the mixed Latin and Cyrillic characters in the `latin_homoglyph` examples. In KZ-03 they changed `Aлaяқtарға` to the Cyrillic Kazakh form `Алаяқтарға`, and in KZ-08 they repaired the Latin characters in `Дoнaлльд Tрамп`. Some results were still not exact matches because the models also added punctuation such as commas, question marks, or periods.

**Where a model returned good Kazakh that was not identical to the original,
say so here.** Exact match is not correctness.

> Several models produced good corrections that were not exact string matches. For example, on KZ-02 Gemma, Luna, Terra, and Sol correctly repaired `50% ға` to `50%-ға` but also added a final period, so `exact` was false even though the target error was fixed. Similar differences happened when models added question marks or periods to KZ-04, KZ-05, and KZ-06. Some models also changed grammatical number or wording in KZ-01 while still producing understandable Kazakh.

**Cheapest model that was good enough, and why:**

> Gemma was the cheapest model because its recorded cost was $0.00000. It repaired all of the intended error types in this dataset, including Kazakh/Russian letter substitutions, Latin homoglyphs, missing hyphens, joined words, and doubled letters. Its exact score was only 1 out of 8, but many of the non-exact results differed only because of punctuation or wording rather than failure to repair the intended corruption.

---

## Sublab Harder — open the tokenizer

### A. What a language costs

**`cl100k_base`:**

| Language | Tokens | Chars | Tok/char | × English | $ per 1,000 sentences |
|---|---:|---:|---:|---:|---:|
| kk | 200 | 263 | 0.760 | 3.75 | 0.166667 |
| ru | 129 | 277 | 0.466 | 2.30 | 0.107500 |
| en | 59 | 291 | 0.203 | 1.00 | 0.049167 |

**`o200k_base`:**

| Language | Tokens | Chars | Tok/char | × English | $ per 1,000 sentences |
|---|---:|---:|---:|---:|---:|
| kk | 84 | 263 | 0.319 | 1.58 | 0.070000 |
| ru | 74 | 277 | 0.267 | 1.32 | 0.061667 |
| en | 59 | 291 | 0.203 | 1.00 | 0.049167 |

### B. What a homoglyph does

One row per `latin_homoglyph` sentence in the dataset.

| Sentence id | Foreign char (index, name) | Tokens correct | Tokens corrupted | Δ | Diverges at |
|---|---|---:|---:|---:|---:|
| KZ-03 | 0: A (LATIN CAPITAL LETTER A); 2: a (LATIN SMALL LETTER A); 5: t (LATIN SMALL LETTER T) | 16 | 20 | +4 | 0 |
| KZ-08 | 1: o (LATIN SMALL LETTER O); 3: a (LATIN SMALL LETTER A); 9: T (LATIN CAPITAL LETTER T) | 21 | 24 | +3 | 1 |

**Token pieces around the divergence:**

KZ-03:

```
correct  : ['А', 'лая', 'қ', 'тарға', ' ақша']
corrupted: ['A', 'л', 'a', 'я', 'қ', 't']
```

KZ-08:

```
correct  : ['Д', 'он', 'аль', 'д', ' Т', 'рамп']
corrupted: ['Д', 'o', 'н', 'a', 'л', 'ль']
```

### C. Did it get better?

| Language | cl100k_base | o200k_base | Change |
|---|---:|---:|---:|
| kk | 0.760 | 0.319 | -0.441 (-58.0%) |
| ru | 0.466 | 0.267 | -0.199 (-42.7%) |
| en | 0.203 | 0.203 | 0.000 (0%) |

### Written answers

**1. What is the Kazakh tax?** The ratio against English in both encodings, the
dollar figure from A, and how much it changed between the two tokenizers.

> With `cl100k_base`, Kazakh used 0.760 tokens per character, which was 3.75 times the English rate of 0.203. At the default input rate used in this task, 1,000 average Kazakh sentences would cost about \$0.166667, compared with \$0.049167 for English. With `o200k_base`, Kazakh fell to 0.319 tokens per character, or 1.58 times English, and the cost fell to about \$0.070000 per 1,000 sentences. The Kazakh token-per-character rate therefore decreased by about 58%, from 0.760 to 0.319, and the gap relative to English became much smaller.

**2. Why did the models repair `kaz_to_rus` but struggle with `latin_homoglyph`?** Both are single-letter substitutions and both look almost identical on screen. Use your token streams from B as the evidence. Say what the model actually received in each case.

> The homoglyph examples show that visually similar Latin letters are different Unicode characters and can change the token stream substantially. In KZ-03, the correct sentence used 16 tokens while the corrupted version used 20, an increase of 4 tokens, and the streams diverged immediately at token index 0. In KZ-08, the count increased from 21 to 24 tokens and the streams diverged at index 1. The corrupted words were split into different pieces such as `A`, `л`, `a`, `я` instead of the more natural Cyrillic pieces. This means the model did not receive the same-looking word internally: it received a different and more fragmented sequence of tokens. In my Medium run, all six models still repaired the target Latin homoglyph errors, but these token streams show why homoglyph corruption can make the input less natural and potentially harder to process than ordinary Cyrillic substitutions.

**3. Name one thing this measurement does not explain about your Sublab Medium results.** You measured OpenAI's tokenizers; three of your six models were not OpenAI's. What follows, and what would you have to do to close the gap?

> These measurements do not directly explain the behaviour of Gemma, Qwen, or DeepSeek because `cl100k_base` and `o200k_base` are OpenAI tokenizers, while those models may use different tokenizers and vocabularies. Therefore, their actual token splits may not match the streams measured here. To close this gap, I would need to inspect the tokenizer used by each non-OpenAI model and repeat the same token-count and homoglyph analysis with those model-specific tokenizers.
