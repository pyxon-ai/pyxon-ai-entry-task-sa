# Ground-truth adjudication log

Ground truth was transcribed by Claude from 200-DPI page renders (not human-verified).
Words where the native glyph-layout text **and** Nuqta OCR agreed with each other but not with the
transcription were re-checked against 300–500 DPI crops of the page. Majority vote alone never changed the reference.

| page | word # | original transcription | adjudicated | decision |
|---|---:|---|---|---|
| gazelles_15 | 48 | حَيْرَتِها. | حَيْرَتها. | corrected: page image agrees with both engines |
| gazelles_15 | 59 | أَضْمَرَهُ | أَضْمَرَه | corrected: page image agrees with both engines |
| gazelles_15 | 117 | الْغابَةِ. | الْغَابَةِ. | kept (fatha on غ not clearly visible at 500 DPI) |
| gazelles_15 | 131 | فَقالَتْ | فَقَالَتْ | corrected: page image agrees with both engines |
| gazelles_15 | 142 | لِلْهُمُومِ؟ | للْهُمُومِ؟ | corrected: page image agrees with both engines |
| gazelles_15 | 184 | لِإِسْعادِكَ | لإِسْعادِكَ | corrected: page image agrees with both engines |
| gazelles_15 | 201 | وَلَكِنَّ | وَلكِنَّ | corrected: page image agrees with both engines |
| gazelles_15 | 226 | وَوَقَفَتا | وَوَقَفَتَا | corrected: page image agrees with both engines |
| gazelles_15 | 254 | الْعَزِيزِ. | العَزِيزِ. | corrected: page image agrees with both engines |
| gazelles_15 | 263 | بِإِحْضارِ | بإحْضارِ | corrected: page image agrees with both engines |
| king_15 | 113 | سِلْكِها | سِلْكها | corrected: page image agrees with both engines |
| king_15 | 135 | رافقْتنِي | رافقْتِني | corrected: page image agrees with both engines |
| king_15 | 157 | الأَمَلَ | الأَملَ | corrected: page image agrees with both engines |
| king_15 | 176 | وأَقعَدَتْني | وأَقعَدَتْنِي | corrected: page image agrees with both engines |
| king_15 | 180 | والْحَرَكَةِ، | والْحَرَكةِ، | corrected: page image agrees with both engines |
| king_15 | 186 | وَطَني | وَطَنِي | corrected: page image agrees with both engines |
| stable_15 | 16 | ذلِكَ | ذلكِ | corrected: page image agrees with both engines |
| stable_15 | 23 | تِلْكَ | تِلْكِ | corrected: page image agrees with both engines |
| stable_15 | 77 | ذَلِكَ | ذَلِكِ | corrected: page image agrees with both engines |
| stable_15 | 98 | وَأَيْقَظْنَا | وَأَيْقَظَنَا | corrected: page image agrees with both engines |
| stable_15 | 194 | تِلْكَ | تِلْكِ | corrected: page image agrees with both engines |
| stable_15 | 218 | وَالْكِرْشُ | وَالْكَرِشُ | corrected: page image agrees with both engines |
| stable_15 | 273 | تِلْكَ | تِلْكِ | corrected: page image agrees with both engines |
| stable_15 | 290 | الطِّلِيَّ | الطَّلِيَّ | corrected: page image agrees with both engines |

Pattern: almost every error was a vowel the transcriber *added* that the book does not print
(e.g. `لِلْهُمُومِ` vs printed `للْهُمُومِ`), plus genuine but unusual printed forms (`ذلكِ`, `تِلْكِ`).
Held-out pages are adjudicated the same way only after both engines have run on them; see results.json for which pages were adjudicated.
