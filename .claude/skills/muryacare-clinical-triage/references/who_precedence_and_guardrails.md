# WHO precedence and guardrails

## Which manual applies

The corpus holds short excerpts of four WHO publications. The manifest resource
(`muryacare://guidelines/manifest`) lists them with versions and licences.

| `doc_slug` | Manual | Role |
| :--- | :--- | :--- |
| `who_chw_2011` | Caring for the Sick Child in the Community (2011) | Takes precedence where manuals disagree, because CHWs are the users |
| `who_imci_2014` | IMCI Chart Booklet (2014) | For health facilities. Only passages that agree with the CHW manual are included |
| `who_young_infant_2019` | Management of the Sick Young Infant up to 2 Months (2019) | Replaces the young infant section of IMCI 2014 |
| `who_pcpnc_2015` | Pregnancy, Childbirth, Postpartum and Newborn Care (2015) | Mothers and newborns. WHO says some recommendations have since been updated |

These IMCI 2014 passages were left out because the CHW manual says otherwise:

| Topic | CHW manual 2011 (used) | IMCI 2014 (left out) |
| :--- | :--- | :--- |
| Zinc for diarrhoea | 10 days | 14 days |
| Amoxicillin 250 mg, age 3 up to 5 years | 2 tablets twice daily | 3 tablets twice daily |
| Chest indrawing | Danger sign: refer | Pneumonia: treat with oral amoxicillin |
| Blood in stool | Danger sign: refer | Treat with ciprofloxacin |
| Severe malnutrition (red on MUAC strap) | Danger sign: refer | Some children treated without referral |

Never fill a gap from another manual or from memory. If the excerpts do not say it, the answer
is that the loaded guidelines do not cover it.

## Age bands

Dosing tables give bands such as "Age 2 months up to 12 months". **"Up to" excludes the upper
age**: a child of exactly 12 months is in the next band. `verify_clinical_draft` removes a dose
taken from a band that does not include the patient's age (`dose_age_mismatch`).

## What `check_clinical_thresholds` covers

It applies only cutoffs the excerpts state, each tied to the passage that states it:

| Measurement | Age | Cutoff | Urgent |
| :--- | :--- | :--- | :--- |
| Fast breathing | 2 months up to 12 months | 50 or more a minute | No (treat at home if no danger sign) |
| Fast breathing | 12 months up to 5 years | 40 or more a minute | No |
| Fast breathing | Less than 7 days | 60 or more a minute | Yes |
| MUAC | 6 months up to 5 years | Red: less than 115 mm | Yes (refer) |
| Temperature | Young infant, up to 2 months | 38°C or above, or less than 35.5°C | Yes |

It returns `not_defined_in_loaded_guidelines` for anything else, including fast breathing at 7
days up to 2 months, any fever cutoff for older children, and a millimetre range for any MUAC
band other than red (the CHW manual mentions yellow, but gives no range for it). Say
that the guidelines loaded here do not define it; never supply a cutoff yourself.

## Hausa

1. Screen the question as asked: `screen_danger_signs` reads Hausa and English.
2. Search and draft in English, where the excerpts and the verifier work.
3. Verify the English draft with `verify_clinical_draft`.
4. Translate only the verified statements. Keep every number as digits next to its unit (for
   example "watanni 2" for 2 months) and every medicine name as written (ORS, zinc,
   amoxicillin, AL). Do not add, drop or soften any sign, condition or dose.
5. If you cannot translate a statement faithfully, leave it out and say a clinician should
   confirm it. Leaving it out is safer than an unfaithful translation.

MuryaCare's own Hausa wording has not been reviewed by a Hausa speaker; say so if asked.
