# The six Patram readings

Each page is read six times. The point is not to ask more often but to ask in ways that fail differently. The exact text is in [`zse/prompts.py`](../zse/prompts.py).

| Prompt | What Patram sees | What it is asked | Reply | Token limit |
|---|---|---|---|---:|
| **A** | Whole page | Extract every field, with its own confidence | JSON | 700 |
| **B** | Whole page | The same facts as questions, in a different order | `key: answer` lines | 500 |
| **C_top** | Enlarged top 55% | The questions from B, only from what is visible | `key: answer` lines | 500 |
| **C_bottom** | Enlarged bottom 60% | The questions from B, only from what is visible | `key: answer` lines | 500 |
| **D** | Whole page | Rate blur, skew, noise, resolution, handwriting and readability | JSON | 120 |
| **E** | Whole page | Copy out any text that gives instructions to a reader or a system | Text or `NONE` | 200 |

`A_naive` is prompt A without its safety line. It was used only for 50 comparisons on pages with hidden instructions and is not part of the product.

## Things we learned about prompting Patram

- **Show the format, do not describe it.** When the confidence format was only described, Patram returned plain values. When the prompt showed `{"value": "...", "confidence": "high"}`, it followed it.
- **Three ways to say no.** `null` or `NOT_FOUND` means the field is not on the page. `UNREADABLE` means it is there but cannot be read. The two lead to different decisions.
- **Its own confidence is not enough.** On the 183 unseen receipts, 132 of the 743 fields marked "high" were wrong. That is why confidence is one signal among many.
- **Amounts depend on the document.** GST amounts are requested as plain numbers. Receipt amounts are requested exactly as printed, because Indonesian receipts use both `.` and `,` for thousands.

## Which Patram features this uses

Structured extraction, question answering, reading a chosen region, image quality assessment, abstention and token probabilities. We do not use its table, chart or formula parsing.
