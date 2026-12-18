# Rightsly Labelling Guidelines (v1)

Purpose: every complaint must be labelled the same way by every person (and by the generator).
The 10 labels are FIXED. Never rename, add or remove one without all 4 team members agreeing.

A complaint can have **one or more** labels (multi-label). Label by **what the user is complaining about**,
not by which words appear in the text.

## The 10 labels

| Label | Use when the complaint is mainly about... | Typical examples |
|---|---|---|
| `product_defect` | A physical product that is faulty, damaged, unsafe, not as advertised, or a warranty/service refusal | Phone stops working, AC overheats, warranty repair refused |
| `refund_dispute` | Money that should be returned (refund, deposit, advance, cancelled-service money) and was not, or only partly | Refund not credited, return rejected, deposit not returned |
| `ecommerce` | An online purchase problem: order not delivered, wrong/fake item, seller on a marketplace/app misbehaving | Parcel marked delivered but not received, empty box, seller cancels order |
| `banking_payment` | A bank, card, loan, UPI or payment-system problem (the bank/payment service is the party at fault) | Debited but payment failed, double EMI, unexplained charges, card blocked |
| `cyber_fraud` | The user was cheated or hacked online/by phone: phishing, fake calls, OTP/UPI scams, fake sites, sextortion, fake investment | OTP shared with fake caller, QR code scam, hacked social account |
| `insurance` | Insurance policy or claim problems (health, motor, life, general) | Claim rejected, claim delayed, policy mis-sold, premium hike |
| `telecom` | Mobile, broadband, DTH/SIM service problems | Wrong bill, no internet for days, number port stuck, spam calls |
| `travel` | Flights, hotels, buses, trains, cabs, tour packages | Flight cancelled, baggage lost, hotel booking not honoured |
| `education_service` | Coaching, schools/colleges, online courses, training institutes | Classes not held, fee not returned, fake certificate |
| `other` | A genuine grievance that fits none of the above, or is outside consumer-complaint scope | Noisy neighbour, landlord, salary dispute, potholes, general query |

## Decision rules

1. **Pick every label that is clearly present.** Do not add a label "just in case".
2. **Money that was *lost to a fraudster*** -> `cyber_fraud`. If the user also says the bank failed to
   reverse / block it -> add `banking_payment`.
3. **Money that was *wrongly debited by a bank/payment system* with no scam** -> `banking_payment` only.
4. **A refund problem about a faulty product bought online** -> `product_defect` + `refund_dispute` + `ecommerce`
   (all three are really present).
5. **Refund problem with no product fault** (cancelled trip, withdrawn course, closed membership) ->
   `refund_dispute` + the domain label (`travel` / `education_service`). A subscription or deposit
   with no domain -> `refund_dispute` only.
6. **Fake shopping site / Instagram shop that takes money and vanishes** -> `ecommerce` + `cyber_fraud`.
7. **SIM-swap or fake telecom call that steals money** -> `telecom` + `cyber_fraud`.
8. **Insurance problems stay `insurance` only**, even if money is involved (do not add `refund_dispute`
   unless the complaint is purely about a premium refund and the user frames it as a refund).
9. **Telecom problems stay `telecom` only** (billing errors, outages, port issues).
10. **Real estate, landlord, employer, neighbour, civic issues** are outside consumer scope -> `other`.
11. If the text is too vague to pick any label (for example "I have a problem, please help") -> `other`.
12. Ignore the *remedy* the user asks for (refund / replacement). The remedy is extracted separately by NER;
    it does NOT decide the label.

## Borderline cases (quick reference)

| Situation | Labels |
|---|---|
| Phone stopped working, service centre refuses warranty repair | `product_defect` |
| Defective laptop ordered on an app, seller refuses refund | `product_defect`, `refund_dispute`, `ecommerce` |
| Parcel never arrived, seller silent | `ecommerce` |
| Parcel never arrived AND refund refused | `ecommerce`, `refund_dispute` |
| UPI payment failed, money debited, bank not returning | `banking_payment` |
| Fake bank call took OTP, money gone, bank refuses to reverse | `cyber_fraud`, `banking_payment` |
| Fake investment WhatsApp group | `cyber_fraud` |
| Flight cancelled, refund not paid | `travel`, `refund_dispute` |
| Coaching centre refuses to return fees | `education_service`, `refund_dispute` |
| Builder delayed flat possession | `other` |

## Annotation procedure for the 150-row hand-verified test set

1. Reviewer A reads each row **without** looking at the existing label columns, and writes the labels.
2. Compare with the generated labels. For every disagreement, a second reviewer (B) decides using this document.
3. Fix the label columns in `hand_verified_test.csv` and write `yes` (agreed) or `corrected` in the `verified` column.
4. Record how many rows were corrected; report that number in the evaluation report.
5. If a rule here was unclear, update this file (bump the version) and tell the team.

## Style rules for the data

- All names are fictional. Never use real company names or real people.
- No real Aadhaar, phone, card or account numbers appear in the data (the redaction tests use their own fake values).
- Every row has `source = synthetic`.
