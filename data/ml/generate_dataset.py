#!/usr/bin/env python3
"""
Rightsly | Member 3 | Step 1: SYNTHETIC multi-label complaint dataset generator.

ALL DATA PRODUCED HERE IS SYNTHETIC (template based). It is NOT real citizen data.
Company / bank / airline names are fictional. Any resemblance to real firms is accidental.

How it works (easy to explain in a viva):
  1. Template FAMILIES: each family = a group of related "core" complaint sentences for
     one label (or a label combination). Every family is assigned to exactly ONE split
     (train / val / test / hv), so no template family ever crosses splits (no leakage).
  2. Each complaint = [opener] + core + [detail] + [prior attempt] + [what the user wants],
     with random slots (rupee amount, Indian city, company, date, ...).
  3. Near-duplicates are removed (TF-IDF cosine similarity) inside a family and across splits.
  4. Light noise is added AFTER de-duplication: typos, lower-casing, some Hinglish.
  5. A separate hand-verifiable test set (150 rows, `hv` families) uses different templates
     AND different opener/detail/attempt/ask wording than the main data.

Run (from repo root, Windows):   python data\\ml\\generate_dataset.py
Outputs (in data/ml/): train.csv val.csv test.csv hand_verified_test.csv all_main.csv DATASHEET.md
"""
import argparse
import random
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# --------------------------------------------------------------------------------------
# Fixed label list (shared brief, never rename)
# --------------------------------------------------------------------------------------
LABELS = ["product_defect", "refund_dispute", "ecommerce", "banking_payment", "cyber_fraud",
          "insurance", "telecom", "travel", "education_service", "other"]

SEED = 42
MIN_PER_LABEL = 120      # requirement: at least 120 examples per label (main set)
WITHIN_FAMILY_THR = 0.85  # cosine similarity above this = near-duplicate inside a family
CROSS_SPLIT_THR = 0.80    # cosine similarity above this = near-duplicate across splits

# Target rows per family
S, M, m, H = 40, 35, 25, 10   # single-label / major composite / minor composite / hand-verified

# --------------------------------------------------------------------------------------
# Slot value pools (fictional names only)
# --------------------------------------------------------------------------------------
CITIES = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Vijayawada", "Chennai", "Pune", "Kolkata",
          "Jaipur", "Lucknow", "Kochi", "Visakhapatnam", "Ahmedabad", "Nagpur", "Bhopal", "Indore",
          "Patna", "Guwahati", "Coimbatore", "Chandigarh"]
ITEMS = ["smartphone", "laptop", "washing machine", "refrigerator", "LED TV", "air conditioner",
         "mixer grinder", "microwave oven", "water purifier", "wireless earbuds", "induction cooktop",
         "ceiling fan", "geyser", "tablet", "smartwatch", "inverter battery"]
COMPANIES = ["Zorvia Retail", "Kelmart", "Brivo Electronics", "Nexora Stores", "Tavora Appliances",
             "Pixelhub", "Orbitra Mart", "Veloxa Online", "Greenleaf Home Goods", "Dealnest"]
APPS = ["ShopWave", "MegaBazaar", "KartNest", "BuyRight", "CartZilla", "DealDock"]
BANKS = ["Sunvalley Bank", "Meridian Bank", "Crestline Bank", "Harbor Trust Bank", "Ardent Co-operative Bank"]
TELCOS = ["Telwave", "Skylink Mobile", "Airnova", "FiberCrest Broadband", "Netora"]
INSURERS = ["Shieldwell Insurance", "Lifeassure Co", "SafeHaven General Insurance", "Trustcover Health"]
AIRLINES = ["SkyJet Airways", "Bluewing Air", "Cloudline Airways"]
TRAVCOS = ["TripNest", "Wanderly Travels", "GoRoute Bus", "Tripora", "Holidayo Tours"]
INSTITUTES = ["BrightPath Academy", "Learnova Institute", "Edunext Coaching", "SkillForge Online",
              "Zenith Coaching Classes"]
COURSES = ["data science", "spoken English", "UPSC preparation", "digital marketing", "NEET coaching",
           "web development", "banking exam preparation"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def rupees(rng, lo, hi):
    """Random rupee amount written in a random Indian style (Rs, rupees, INR, k, lakh, commas)."""
    step = 50 if hi <= 5000 else 500
    n = max(rng.randint(lo // step, hi // step) * step, step)
    style = rng.randint(0, 6)
    if style == 0:
        return f"Rs {n:,}"
    if style == 1:
        return f"Rs.{n}"
    if style == 2:
        return f"\u20b9{n:,}"
    if style == 3:
        return f"{n} rupees"
    if style == 4:
        return f"INR {n:,}"
    if style == 5:
        if n >= 100000:
            return f"Rs {n / 100000:g} lakh"
        return f"Rs {n // 1000}k" if n % 1000 == 0 else f"Rs {n}"
    return f"rs {n}"


def when(rng):
    """Date phrase that already contains its own preposition (templates never add 'on')."""
    k = rng.randint(0, 5)
    if k == 0:
        return f"on {rng.randint(1, 28)} {rng.choice(MONTHS)}"
    if k == 1:
        return f"last {rng.choice(WEEKDAYS)}"
    if k == 2:
        return f"{rng.randint(2, 20)} days ago"
    if k == 3:
        return "yesterday"
    if k == 4:
        return f"on {rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026"
    return f"in {rng.choice(MONTHS)}"


def make_slots(rng):
    item = rng.choice(ITEMS)
    return dict(
        item=item, a_item=("an " if item[0].lower() in "aeiou" else "a ") + item,
        co=rng.choice(COMPANIES), app=rng.choice(APPS), city=rng.choice(CITIES),
        bank=rng.choice(BANKS), tel=rng.choice(TELCOS), insurer=rng.choice(INSURERS),
        airline=rng.choice(AIRLINES), travco=rng.choice(TRAVCOS), inst=rng.choice(INSTITUTES),
        course=rng.choice(COURSES), days=rng.randint(2, 45), hrs=rng.randint(3, 12),
        n=rng.choice([2, 3, 4, 5, 6]), when=when(rng),
        amt=rupees(rng, 800, 60000), smallamt=rupees(rng, 99, 2500), bigamt=rupees(rng, 30000, 600000),
    )


# --------------------------------------------------------------------------------------
# Context pools: MAIN (train/val/test) and HV (hand-verified set uses different wording)
# --------------------------------------------------------------------------------------
MAIN_OPENERS = ["", "Hello,", "Sir/Madam,", "I want to raise a complaint.", "Need urgent help.",
                "I am writing about a problem.", "Please help me.", "This happened {when}."]
MAIN_DETAILS = ["I live in {city}.", "This happened in {city}.", "I am a regular customer.",
                "I have all the screenshots with me.", "I have the bill saved.", "It happened {when}.",
                "I have the order number and invoice.", "I have been a customer for years.",
                "I am a senior citizen and this is very stressful."]
MAIN_ATTEMPTS = ["I called customer care {n} times but got no proper reply.",
                 "I have already emailed them twice and nobody answered.",
                 "I raised a complaint with {co} {when} but nothing has happened.",
                 "They keep giving me a new ticket number every time.",
                 "I visited the office in person but they sent me away.",
                 "I have not tried to contact them yet.",
                 "They said they will call back but never did."]
ASKS_GENERIC = ["I want a full refund.", "I want my money back.", "I want compensation for the trouble.",
                "Kindly tell me where to complain.", "I want this resolved quickly.",
                "I want the amount of {amt} back.", "Please guide me what to do next.",
                "I want action against them."]
ASKS_BY_LABEL = {
    "product_defect": ["Please help me get a replacement.", "I need the repair done or a replacement.",
                       "I want the faulty item replaced."],
    "cyber_fraud": ["I want the fraudsters traced.", "Please help me recover my money.",
                    "I want to report this fraud officially.", "How do I report this cyber crime?"],
    "insurance": ["I want my claim settled.", "Please help me get the claim amount released.",
                  "I want the policy decision reviewed."],
    "telecom": ["I want the wrong charges reversed.", "Fix the service or let me exit without penalty.",
                "I want a proper compensation for the downtime."],
    "banking_payment": ["I want the amount reversed to my account.", "Please help me get the charges reversed."],
    "travel": ["I want a refund or a rebooking.", "I want compensation for the disruption."],
    "education_service": ["I want my fees back.", "I want the promised classes delivered."],
    "other": ["Please tell me whom to approach.", "I want action to be taken.", "Where should I complain?"],
}
MAIN_POOLS = dict(openers=MAIN_OPENERS, details=MAIN_DETAILS, attempts=MAIN_ATTEMPTS)

HV_POOLS = dict(
    openers=["", "", "Dear team,", "I am facing an issue.", "Kindly look into this.", "To whom it may concern,"],
    details=["I stay in {city}.", "This went on {when}.", "I can share photos if needed.",
             "My family is also affected.", "I kept the payment message."],
    attempts=["I wrote to their support {n} times with no luck.", "Nobody from the company has contacted me.",
              "I followed up in person last week but there was no change.",
              "Their helpline just repeats the same line.", "I have not contacted anyone else so far."],
    asks=["Please advise me what to do.", "I need my problem sorted out.", "I would like this to be corrected.",
          "Kindly help me get justice.", "Tell me which office handles this."],
)

HINGLISH = ["Bahut pareshaan hoon, please madad kijiye.", "Paisa wapas dilwaiye please.",
            "Koi sun hi nahi raha.", "Customer care wale bas wait karne bolte hain.",
            "Jaldi action lijiye.", "Ye bahut galat hai.", "Please kuch solution bataiye."]

# --------------------------------------------------------------------------------------
# Template families. (name, split, labels, cores, target_rows)
# split: train / val / test (main data) or hv (hand-verified test set)
# --------------------------------------------------------------------------------------
FAMILIES = []


def fam(name, split, labels, cores, target):
    FAMILIES.append(dict(name=name, split=split, labels=labels, cores=cores, target=target))


# ---- product_defect
fam("pd_stopped", "train", ["product_defect"], [
    "The {item} I bought from {co} for {amt} stopped working just {days} days after purchase.",
    "My new {item} developed a major fault within {days} days of use. It cost me {amt}.",
    "I paid {amt} for {a_item} and it hardly works. It keeps switching off by itself.",
    "Maine {co} se {item} liya {amt} mein, {days} din mein hi kharab ho gaya."], S)
fam("pd_warranty", "train", ["product_defect"], [
    "The {item} is under warranty but the service centre keeps refusing to repair it.",
    "{co} service centre has been delaying the repair of my {item} for over {days} days despite a valid warranty.",
    "Warranty claim for my {item} was rejected saying physical damage, but I never damaged it."], S)
fam("pd_safety", "val", ["product_defect"], [
    "My {item} overheated and gave off smoke while charging. This is a serious safety issue.",
    "The {item} sparked and tripped the electricity in my house within a week of buying it.",
    "The battery of the {item} swelled up after {days} days and the back panel is bulging."], S)
fam("pd_spec", "test", ["product_defect"], [
    "The {item} does not match the specifications advertised, the capacity is much lower.",
    "It was sold as brand new but the {item} shows scratches and signs of earlier use.",
    "The {item} will not charge properly and the screen flickers constantly, clearly a hardware defect."], S)

# ---- refund_dispute
fam("rd_not_credited", "train", ["refund_dispute"], [
    "I returned the order {days} days ago but the refund of {amt} has still not been credited to my account.",
    "A refund of {amt} was promised within 7 working days but it has been {days} days and nothing has come.",
    "They keep saying the refund is processed but no amount has reached my account.",
    "Return kar diya {days} din pehle, lekin {amt} ka refund abhi tak nahi mila."], S)
fam("rd_return_rejected", "train", ["refund_dispute"], [
    "My return request was rejected without any valid reason even though the product was unopened.",
    "{co} refused to take back the item and says it is non-returnable, but this was not mentioned when I paid {amt}.",
    "They are refusing the refund of {amt} citing a policy that was never shown to me."], S)
fam("rd_partial", "val", ["refund_dispute"], [
    "I was refunded only part of the money; I paid {amt} but received just {smallamt} back.",
    "{co} deducted heavy cancellation charges and gave back only a fraction of {amt}.",
    "The refund came as store credit instead of the original payment method, which I did not agree to."], S)
fam("rd_service", "test", ["refund_dispute"], [
    "I cancelled the subscription within the trial period but was still charged {smallamt} and they will not return it.",
    "The deposit of {amt} has not been returned even after I closed the membership.",
    "The advance of {amt} paid for the service is not being returned even though the work never started."], S)

# ---- ecommerce
fam("ec_not_delivered", "train", ["ecommerce"], [
    "My order from {co} placed {when} shows delivered on the app but I never received the package.",
    "The parcel has been stuck in transit for {days} days and the courier is not responding.",
    "The order was cancelled by the seller on {app} without any reason after I had paid {amt}.",
    "{app} pe order kiya tha par parcel abhi tak nahi aaya aur seller reply nahi karta."], S)
fam("ec_wrong_item", "train", ["ecommerce"], [
    "I ordered {a_item} online but received a completely different product.",
    "The seller on {app} sent an empty box instead of the {item}.",
    "I got a used and repacked {item} though I ordered a new one on {app}."], S)
fam("ec_seller", "val", ["ecommerce"], [
    "The seller on {app} is not replying to my messages about my order and the support chat is useless.",
    "{co} cancelled my order after the sale price ended and listed it again at a higher price.",
    "Seller {co} is asking me to pay extra delivery charges after I already paid at checkout on {app}."], S)
fam("ec_fake", "test", ["ecommerce"], [
    "The product listed on {app} looks like a fake copy and not the original brand item.",
    "The expiry date on the packet delivered by {co} is already over.",
    "The reviews on {app} looked paid and the {item} I received is nothing like the listing."], S)

# ---- banking_payment
fam("bp_failed_txn", "train", ["banking_payment"], [
    "My UPI payment of {amt} failed but the money was debited from my {bank} account and has not come back.",
    "An amount of {amt} was deducted twice for one transaction on {bank} net banking.",
    "The ATM did not dispense cash but {bank} debited {amt} from my account.",
    "UPI se {amt} kat gaye par transaction fail ho gaya, {bank} paisa wapas nahi kar raha."], S)
fam("bp_charges", "train", ["banking_payment"], [
    "{bank} charged me unexpected fees of {smallamt} on my savings account without informing me.",
    "The credit card statement shows interest and late charges that I never agreed to, total {smallamt}.",
    "A minimum balance penalty was deducted by {bank} even though I maintained the balance."], S)
fam("bp_loan", "val", ["banking_payment"], [
    "{bank} is not issuing the no dues certificate even after I paid off my loan fully.",
    "The EMI of {smallamt} was auto debited twice this month by {bank} and they refuse to reverse it.",
    "The loan processing fee was increased after sanction and {bank} will not explain."], S)
fam("bp_card", "test", ["banking_payment"], [
    "My debit card was blocked by {bank} without notice and I could not access my money for {days} days.",
    "A cheque deposited {days} days ago is still not cleared and {bank} gives no explanation.",
    "{bank} is not resolving my complaint about incorrect entries in my passbook."], S)

# ---- cyber_fraud
fam("cf_phishing", "train", ["cyber_fraud"], [
    "I received a message with a link saying my account will be blocked, I clicked it and then money was stolen.",
    "Someone called pretending to be from the KYC department and asked for my details and OTP, after which {amt} was lost.",
    "A fake customer care number I found online made me install an app and my wallet was emptied.",
    "Kisi ne fake call karke OTP maanga aur mere account se {amt} nikal liye."], S)
fam("cf_upi_scam", "train", ["cyber_fraud"], [
    "A buyer on {app} sent a payment request and when I approved it, {amt} was taken from me instead of credited.",
    "I scanned a QR code to receive money but {amt} got debited, it was a scam.",
    "A stranger tricked me into sending {amt} by UPI claiming it was a wrong transfer."], S)
fam("cf_invest", "val", ["cyber_fraud"], [
    "I was added to a WhatsApp group promising high returns and I lost {bigamt} to the scammers.",
    "A fake job offer asked me to pay a registration fee of {smallamt} and then disappeared.",
    "An online trading platform showed profits but blocked my withdrawal after I invested {bigamt}; it looks like a scam."], S)
fam("cf_identity", "test", ["cyber_fraud"], [
    "Someone made a fake profile with my photos and is asking my friends for money.",
    "My social media account was hacked and the hacker is demanding {smallamt} to return it.",
    "A scammer threatened to leak my private photos unless I paid {smallamt}."], S)

# ---- insurance
fam("in_claim_rejected", "train", ["insurance"], [
    "My health insurance claim of {amt} was rejected by {insurer} saying pre-existing disease, which is not true.",
    "{insurer} rejected my motor insurance claim after the accident {when} for a minor technical reason.",
    "The claim for my hospitalisation was denied although the policy was active and the premium paid.",
    "{insurer} ne mera claim reject kar diya jabki premium time pe bhara tha."], S)
fam("in_delay", "train", ["insurance"], [
    "{insurer} has not settled my claim even after {days} days of submitting all documents.",
    "The surveyor never visited and my vehicle claim is pending for months with {insurer}.",
    "Cashless approval was refused at the hospital by {insurer} and I had to pay {amt} myself."], S)
fam("in_mis", "val", ["insurance"], [
    "The agent sold me a policy as a savings plan but it is actually an insurance product with a long lock in.",
    "{insurer} says the policy lapsed though I paid every premium on time.",
    "The premium of {amt} was increased sharply at renewal without any prior intimation from {insurer}."], S)
fam("in_cancel", "test", ["insurance"], [
    "I want to cancel my policy within the free look period but {insurer} is not returning the premium.",
    "The maturity amount of my policy is much lower than promised and {insurer} is not clarifying.",
    "The nominee details were wrongly entered by {insurer} and now the claim is stuck."], S)

# ---- telecom
fam("tl_billing", "train", ["telecom"], [
    "{tel} sent a bill of {amt} for my postpaid plan though I use a fixed {smallamt} plan.",
    "I was charged for value added services that I never activated by {tel}.",
    "{tel} deducted balance for a data pack and still the data was not provided.",
    "{tel} ka internet {days} din se band hai aur koi theek karne nahi aata."], S)
fam("tl_network", "train", ["telecom"], [
    "The broadband from {tel} has been down for {days} days and nobody comes to fix it.",
    "Internet speed is far below what {tel} promised in the plan and complaints are ignored.",
    "The mobile network in my area is poor, calls drop constantly, and {tel} gives no solution."], S)
fam("tl_port", "val", ["telecom"], [
    "My number port request has been pending with {tel} for {days} days and I have no service.",
    "{tel} disconnected my SIM without notice and I cannot recover my number.",
    "{tel} keeps sending spam calls and messages even after I registered on do not disturb."], S)
fam("tl_plan", "test", ["telecom"], [
    "The plan validity was cut short by {tel} while the advertisement said one year.",
    "{tel} refused to close my broadband connection and keeps charging rental after I returned the router.",
    "Installation of my new connection was promised in 2 days but it has been {days} days."], S)

# ---- travel
fam("tr_flight", "train", ["travel"], [
    "My flight with {airline} was cancelled and no alternate flight or refund was offered.",
    "{airline} lost my baggage on the flight to {city} and has not compensated me.",
    "{airline} delayed my flight by {hrs} hours and gave no food or compensation.",
    "{airline} ne flight cancel kar di aur paisa wapas nahi diya."], S)
fam("tr_booking", "train", ["travel"], [
    "I booked a hotel through {travco} for {amt} but the hotel said they had no booking.",
    "{travco} charged me extra convenience fees that were not shown while booking tickets.",
    "The tour package from {travco} had much lower quality hotels than promised in the brochure."], S)
fam("tr_bus", "val", ["travel"], [
    "The private bus operator cancelled my ticket on the day of travel and refused to return the fare.",
    "{travco} booked wrong dates on my ticket and now says changes are not allowed.",
    "The bus broke down midway to {city} and the operator left passengers stranded for {hrs} hours."], S)
fam("tr_cab", "test", ["travel"], [
    "The cab driver took a longer route to {city} and charged {smallamt} extra.",
    "The cab app showed a fixed fare but the final bill from {travco} was much higher.",
    "My hotel room in {city} was dirty and nothing like the photos, and the manager refused any adjustment."], S)

# ---- education_service
fam("ed_coaching", "train", ["education_service"], [
    "I paid {amt} fee to {inst} for coaching but the classes are not conducted as promised.",
    "{inst} promised placement assistance but nothing is provided after paying {amt}.",
    "Faculty keeps changing at {inst} and the course content is incomplete.",
    "{inst} ne {amt} fees le li lekin classes theek se nahi hoti."], S)
fam("ed_online", "train", ["education_service"], [
    "The online course on {course} from {inst} had no support and the videos are outdated.",
    "{inst} advertised a certificate that is recognised, but it turned out to be useless.",
    "After paying {amt} for {course}, my account access was blocked."], S)
fam("ed_fee", "val", ["education_service"], [
    "{inst} is refusing to return my fees of {amt} after I withdrew before the course started.",
    "The institute collected extra charges beyond the fee structure given at admission.",
    "{inst} is not handing over my original certificates until I pay an additional {smallamt}."], S)
fam("ed_other", "test", ["education_service"], [
    "The hostel facilities promised by {inst} are not provided though I pay {amt} per year.",
    "{inst} advertised a particular faculty team that never turned up for my {course} classes.",
    "The mock tests and study material from {inst} were never delivered despite full payment."], S)

# ---- other (out of scope for consumer categories)
fam("ot_neighbour", "train", ["other"], [
    "My neighbour plays loud music every night and does not listen to requests.",
    "There is a stray dog menace in our colony and the municipal office does not respond.",
    "The road in front of my house is full of potholes and nobody is repairing it.",
    "Padosi roz raat ko tez awaaz mein music bajata hai, koi sunwai nahi."], S)
fam("ot_property", "train", ["other"], [
    "My landlord is not returning the security deposit and is also entering my flat without permission.",
    "The builder has delayed handing over possession of my flat by two years.",
    "My housing society is charging maintenance beyond the agreed amount."], S)
fam("ot_work", "val", ["other"], [
    "My employer has not paid my salary for the last {days} days.",
    "I was terminated from my job without notice or any settlement.",
    "A colleague keeps harassing me at work and HR is not helping."], S)
fam("ot_general", "test", ["other"], [
    "I want to know how to apply for a new ration card, can anyone help.",
    "I am not sure what to do, someone is troubling me and I do not know whom to complain to.",
    "The street light is not working in our area and the power supply is faulty."], S)

# ---- MAJOR composites: cyber_fraud + banking_payment
CFB = ["cyber_fraud", "banking_payment"]
fam("cfb_otp", "train", CFB, [
    "A fraudster got my OTP on a call and {amt} was debited from my {bank} account. {bank} is not helping to reverse it.",
    "I got a fake bank alert, shared my card details, and {amt} was withdrawn from my {bank} account.",
    "Unknown transactions of {amt} happened on my {bank} credit card after I shared the OTP with a caller."], M)
fam("cfb_upi", "train", CFB, [
    "Scammers made me pay {amt} through UPI on {app}, and {bank} refuses to block or refund the transaction.",
    "I reported a fraudulent UPI transaction of {amt} to {bank} but they say it was authorised by me.",
    "My {bank} account was hacked via a phishing link and {amt} was transferred out within minutes."], M)
fam("cfb_sim", "val", CFB, [
    "Someone took a duplicate SIM and used net banking to transfer {amt} from my {bank} account.",
    "A fake {bank} KYC update link was used by criminals to drain my account of {amt}.",
    "Money of {amt} was moved out through a fraudulent loan app that accessed my {bank} details."], M)
fam("cfb_card", "test", CFB, [
    "Card cloning at a petrol pump led to unauthorised withdrawals of {amt} from my {bank} account.",
    "I received a message from a fake {bank} helpline and lost {amt} when I followed their instructions.",
    "A fake refund call asked me to enter my UPI PIN and {amt} was debited from my {bank} account."], M)

# ---- MAJOR composites: product_defect + refund_dispute + ecommerce
PRE = ["product_defect", "refund_dispute", "ecommerce"]
fam("pre_defect_return", "train", PRE, [
    "I ordered {a_item} on {app} for {amt}, it arrived defective, and {co} rejected my return and refund.",
    "The {item} I bought online stopped working in {days} days and the seller is refusing to refund {amt}.",
    "I received a faulty {item} from {co} on {app}; replacement is not being done and the refund is denied."], M)
fam("pre_damaged", "train", PRE, [
    "The {item} arrived with a broken body, I raised a return on {app}, but no pickup came and no refund yet.",
    "My online order of {a_item} was delivered damaged, the seller {co} blames the courier and will not refund {amt}.",
    "The {item} from {app} was dead on arrival and {co} keeps closing my refund tickets."], M)
fam("pre_warranty_online", "val", PRE, [
    "I bought {a_item} from {co} via {app}; it is defective and they ask me to approach the brand while refusing to refund {amt}.",
    "I ordered a defective {item} online, the return window closed because the seller delayed pickup, and now they will not refund {amt}.",
    "Seller {co} on {app} refuses a refund for a faulty {item}, saying the product is not returnable."], M)
fam("pre_replace", "test", PRE, [
    "The {item} I got from {app} was defective, I accepted a replacement that was also faulty, and {co} will not refund {amt}.",
    "My online purchase of {a_item} from {co} was faulty, a refund was promised but only a coupon was given instead.",
    "I ordered {a_item} via {app}, it malfunctioned within {days} days and {co} support stopped replying about my refund."], M)

# ---- MINOR composites (train / val / test, 2 cores each)
ECF = ["ecommerce", "cyber_fraud"]
fam("ecf_train", "train", ECF, [
    "I ordered {a_item} from a website that looked genuine, paid {amt} by UPI and the site vanished.",
    "The online store took full payment of {amt} and never delivered; the website and phone number are now switched off."], m)
fam("ecf_val", "val", ECF, [
    "An Instagram shop took an advance of {amt} for {a_item} and blocked me afterwards.",
    "A fake shopping site offered a big discount on {a_item}; after payment the order never arrived and it is a fraud."], m)
fam("ecf_test", "test", ECF, [
    "A caller asked me to pay {amt} in advance for a cash on delivery parcel, and the seller turned out to be a scammer.",
    "I paid {amt} on a copy of a famous shopping website and there is no order record, probably a phishing site."], m)

TRR = ["travel", "refund_dispute"]
fam("trr_train", "train", TRR, [
    "{airline} cancelled my flight and the refund of {amt} has not come after {days} days.",
    "I cancelled my {travco} booking on time but they still have not returned the refund of {amt}."], m)
fam("trr_val", "val", TRR, [
    "My hotel booking through {travco} was cancelled by the hotel, and my {amt} is not refunded.",
    "{airline} promised a refund for the cancelled trip to {city} but has been stalling for {days} days."], m)
fam("trr_test", "test", TRR, [
    "Tour operator {travco} cancelled the trip and offered credit instead of returning {amt}.",
    "My bus ticket was cancelled by the operator and the fare of {amt} is not refunded despite many calls."], m)

EDR = ["education_service", "refund_dispute"]
fam("edr_train", "train", EDR, [
    "I left the course at {inst} within the first week but they will not refund the {amt} fee.",
    "{inst} closed the batch and is not returning the fees of {amt} I paid."], m)
fam("edr_val", "val", EDR, [
    "{inst} promised a full refund if not satisfied but is now refusing to return {amt}.",
    "The online course {course} was cancelled by {inst} and the refund of {amt} is pending for {days} days."], m)
fam("edr_test", "test", EDR, [
    "I paid {amt} to {inst} for admission, the seat was not confirmed, and they will not give the money back.",
    "The coaching centre changed the schedule, I could not attend, and now they deny any refund of {amt}."], m)

TCF = ["telecom", "cyber_fraud"]
fam("tcf_train", "train", TCF, [
    "I got a call saying my {tel} SIM will be blocked unless I verify; they cheated me of {amt}.",
    "SIM swap fraud: my {tel} number stopped working and then money disappeared from my wallet."], m)
fam("tcf_val", "val", TCF, [
    "A spam caller claiming to be from {tel} asked me to install an app and stole {amt}.",
    "A fake {tel} KYC message led me to a link and my wallet money of {amt} was taken."], m)
fam("tcf_test", "test", TCF, [
    "Someone got a duplicate of my {tel} SIM and used it for scams in my name.",
    "A call from fake {tel} customer care made me share an OTP and I lost {amt}."], m)

# ---- HAND-VERIFIED test set families (different templates + different context wording)
HV = "hv"
fam("hv_pd", HV, ["product_defect"], [
    "Within a week the {item} began to hang and restart repeatedly, it is clearly faulty. Price paid was {amt}.",
    "I am unhappy with the {item}: the motor burnt out and {co} says it is not covered under guarantee.",
    "A technician visited for my {item} three times and could not fix the same problem."], H)
fam("hv_rd", HV, ["refund_dispute"], [
    "The money for the cancelled booking, {amt}, never came back to my bank account.",
    "The company keeps asking me to wait another {days} days for my refund of {amt}.",
    "I was told the amount would be reversed in 5 days; it has been {days} days."], H)
fam("hv_ec", HV, ["ecommerce"], [
    "A package from {app} was marked delivered but my neighbours say the courier never came.",
    "The marketplace seller sent a different colour and size of the {item} than what I picked at checkout.",
    "My {app} order stays on processing and the seller will not dispatch it."], H)
fam("hv_bp", HV, ["banking_payment"], [
    "A net banking transfer of {amt} through {bank} shows pending and the receiver has not received it.",
    "My {bank} account was debited for an EMI that I had already cleared last month.",
    "{bank} branch staff refuse to update my KYC and my account is frozen."], H)
fam("hv_cf", HV, ["cyber_fraud"], [
    "A fraudster pretending to be a courier officer said a parcel in my name had drugs and demanded {amt} to close the case.",
    "I clicked on a lottery message and later found {amt} missing from my wallet app.",
    "A stranger on a matrimony site convinced me to send {amt} and then stopped replying."], H)
fam("hv_in", HV, ["insurance"], [
    "{insurer} denied my hospital bill reimbursement of {amt} citing a waiting period although I had been covered for {days} months.",
    "My two wheeler policy renewal was not processed by {insurer} and now my claim after an accident is declined.",
    "Despite submitting every paper, the agent of {insurer} says the file is incomplete each time."], H)
fam("hv_tl", HV, ["telecom"], [
    "The recharge of {smallamt} I did on {tel} was not credited and I have no balance.",
    "My {tel} fibre connection keeps disconnecting every evening and the engineer visits do nothing.",
    "My postpaid bill from {tel} includes roaming charges although I never left {city}."], H)
fam("hv_tr", HV, ["travel"], [
    "The airline changed my departure time by {hrs} hours at the last minute and refused to rebook.",
    "A train ticket booked through {travco} was in waiting and the amount was not returned automatically.",
    "The resort in {city} I booked through {travco} denied entry saying rooms were full."], H)
fam("hv_ed", HV, ["education_service"], [
    "The tutor at {inst} was absent for most sessions of my {course} programme.",
    "{inst} hid additional exam charges and only told me after I joined and paid {amt}.",
    "The placement promised by {inst} turned out to be an internship with no salary."], H)
fam("hv_ot", HV, ["other"], [
    "The water supply in our locality has been irregular for months and the ward office ignores us.",
    "A shopkeeper next door has encroached on the footpath and blocked my gate.",
    "My landlord raised the rent suddenly and threatens to evict me."], H)
fam("hv_cfb", HV, CFB, [
    "A caller posing as {bank} staff made me read out a code and {amt} left my account in minutes.",
    "An unauthorised UPI debit of {amt} appeared after I used a fake payment link, and {bank} has not blocked my account.",
    "A scam message about card reward points led to {amt} being taken from my {bank} credit card."], H)
fam("hv_pre", HV, PRE, [
    "Online I bought {a_item} that was faulty from day one and the platform will neither replace it nor give back {amt}.",
    "A defective {item} was delivered by {co}; the return request was closed automatically and the refund denied.",
    "The {item} bought through {app} died in a week and the seller wants me to pay again for repair instead of refunding {amt}."], H)
fam("hv_ecf", HV, ECF, [
    "The online shop accepted {amt} and then its page was removed, I think it was set up to cheat people.",
    "A page promoting cheap {item} on social media took my payment of {amt} and vanished.",
    "I paid for the {item} on a website that copies a known brand, and the order never existed."], H)
fam("hv_trr", HV, TRR, [
    "My ticket with {airline} was cancelled by them but they only gave me a voucher and not my {amt} back.",
    "The hotel booking was cancelled at their end and {travco} is not returning {amt}.",
    "I did not travel as {airline} cancelled the flight and the cash refund never arrived."], H)
fam("hv_tcf", HV, TCF, [
    "Someone pretending to be from {tel} asked for a code sent to my phone and withdrew {amt} from my wallet.",
    "My {tel} connection suddenly went dead and soon after there were fraudulent bank alerts.",
    "A fake {tel} offer message on WhatsApp led to {amt} being stolen from my account."], H)


# --------------------------------------------------------------------------------------
# Text building and noise
# --------------------------------------------------------------------------------------
def build_text(family, rng):
    """Assemble one clean complaint from a family's core + generic context pieces."""
    hv = family["split"] == HV
    pools = HV_POOLS if hv else MAIN_POOLS
    if hv:
        asks = pools["asks"]
    else:
        asks = []
        for lb in family["labels"]:
            asks += ASKS_BY_LABEL.get(lb, ASKS_GENERIC)
    parts = []
    if rng.random() < 0.35:
        parts.append(rng.choice(pools["openers"]))
    parts.append(rng.choice(family["cores"]))
    if rng.random() < 0.45:
        parts.append(rng.choice(pools["details"]))
    if rng.random() < 0.60:
        parts.append(rng.choice(pools["attempts"]))
    if rng.random() < 0.65:
        parts.append(rng.choice(asks))
    text = " ".join(p for p in parts if p).format(**make_slots(rng))
    return re.sub(r"\s+", " ", text).strip()


def add_typos(text, rng, p=0.04):
    """Randomly corrupt a few alphabetic words (swap / drop / double a letter)."""
    out = []
    for w in text.split(" "):
        if w.isalpha() and len(w) > 4 and rng.random() < p:
            i = rng.randint(1, len(w) - 2)
            op = rng.randint(0, 2)
            if op == 0:
                w = w[:i] + w[i + 1] + w[i] + w[i + 2:]   # swap neighbours
            elif op == 1:
                w = w[:i] + w[i + 1:]                       # drop a letter
            else:
                w = w[:i] + w[i] + w[i:]                    # double a letter
        out.append(w)
    return " ".join(out)


def noisify(text, rng):
    """Realistic messiness, applied AFTER de-duplication."""
    if rng.random() < 0.30:
        text = add_typos(text, rng)
    if rng.random() < 0.15:
        text = text + " " + rng.choice(HINGLISH)
    r = rng.random()
    if r < 0.10:
        text = text.lower()
    elif r < 0.18:
        text = text.rstrip(".")
    return text


def normalise_for_dedupe(text):
    """Digits -> 0 so that amounts/dates alone do not make two texts look different."""
    t = re.sub(r"\d+", "0", text.lower())
    return re.sub(r"[^a-z0 ]", " ", t)


# --------------------------------------------------------------------------------------
# De-duplication helpers
# --------------------------------------------------------------------------------------
def select_in_family(X, idx, target, thr):
    sub = X[idx]
    sim = (sub @ sub.T).toarray()
    kept = []
    for j in range(len(idx)):
        if not kept or sim[j, kept].max() < thr:
            kept.append(j)
            if len(kept) >= target:
                break
    return [idx[j] for j in kept]


def drop_similar(X, rows, ref, thr):
    """Remove `rows` that are too similar to anything in `ref` (cross-split near-duplicates)."""
    if not rows or not ref:
        return rows
    mx = (X[rows] @ X[ref].T).max(axis=1).toarray().ravel()
    return [r for r, v in zip(rows, mx) if v < thr]


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def write_datasheet(path, dfs, seed):
    main = pd.concat([dfs["train"], dfs["val"], dfs["test"]])
    sizes = [[k, len(v), v["template_family"].nunique()] for k, v in dfs.items()]
    label_rows = [[lb] + [int(dfs[s][lb].sum()) for s in ("train", "val", "test", "hand_verified_test")]
                  + [int(main[lb].sum())] for lb in LABELS]
    multi = (main[LABELS].sum(axis=1) > 1).mean() * 100
    text = f"""# Rightsly Complaint Dataset: Datasheet

## IMPORTANT: this dataset is SYNTHETIC
Every complaint was generated by `generate_dataset.py` from hand-written templates with random slots
(amounts, Indian cities, dates, **fictional** company/bank names). It is **not** real citizen data and
must never be presented as such. Any resemblance to real firms is accidental. The `source` column is
`synthetic` for every row.

## Purpose
Train and evaluate the multi-label complaint classifier of the Rightsly educational prototype
(10 fixed labels). Results measured on this data are **indicative only** and will not match
performance on real, messy user text.

## Generation
- Seed: {seed} (re-running gives identical files)
- Method: template families -> [opener] + core + [detail] + [prior attempt] + [ask] -> slot filling
- Noise added after de-duplication: random typos, lower-casing, missing full stop, ~15% Hinglish sentences
  (plus a few fully Hinglish core sentences in the training families)
- Near-duplicates removed: TF-IDF cosine > {WITHIN_FAMILY_THR} inside a family, > {CROSS_SPLIT_THR} across splits
  (digits are normalised first, so changing only the amount does not make a row "new")

## Leakage control
Each `template_family` belongs to exactly ONE split. The hand-verified test set uses its own
families AND its own opener / detail / attempt / ask wording.

## Files and sizes
{md_table(["file/split", "rows", "template families"], sizes)}

## Label counts (a row can carry several labels)
{md_table(["label", "train", "val", "test", "hand_verified", "train+val+test"], label_rows)}

Share of multi-label rows in train+val+test: {multi:.1f}%

## Columns
`id`, `complaint_text`, one 0/1 column per label ({", ".join(LABELS)}), `source`, `template_family`.
`hand_verified_test.csv` has one extra empty column, `verified`, for the human reviewer.

## Known limitations
- Language is far cleaner and less varied than real complaints, so scores will look optimistic.
- Only 3-4 core sentences per template family; a model can memorise phrasing patterns.
- Hinglish and typos are simulated, not collected from real users.
- Labels follow `LABELLING_GUIDELINES.md`; borderline categories (e.g. refund_dispute vs ecommerce) are a design choice.
- The 150-row hand-verified set must be read and corrected by a human before it is called "hand-verified".
"""
    path.write_text(text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # 1) over-generate clean candidates for every family
    cands = []  # (family_index, text)
    for fi, f in enumerate(FAMILIES):
        n_cand = (f["target"] + (10 if f["split"] == HV else 0)) * 15
        for _ in range(n_cand):
            cands.append((fi, build_text(f, rng)))

    # 2) TF-IDF vectors for similarity checks
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X = vec.fit_transform([normalise_for_dedupe(t) for _, t in cands])

    # 3) pick unique rows inside each family
    by_family = {}
    for ci, (fi, _) in enumerate(cands):
        by_family.setdefault(fi, []).append(ci)
    chosen = {}
    for fi, idx in by_family.items():
        f = FAMILIES[fi]
        tgt = f["target"] + (10 if f["split"] == HV else 0)
        chosen[fi] = select_in_family(X, idx, tgt, WITHIN_FAMILY_THR)
        if len(chosen[fi]) < f["target"]:
            print(f"WARNING: family {f['name']} produced only {len(chosen[fi])}/{f['target']} unique rows")

    def rows_of(split):
        return [ci for fi, rows in chosen.items() if FAMILIES[fi]["split"] == split for ci in rows]

    # 4) remove near-duplicates ACROSS splits (train has priority)
    train_r = rows_of("train")
    val_r = drop_similar(X, rows_of("val"), train_r, CROSS_SPLIT_THR)
    test_r = drop_similar(X, rows_of("test"), train_r + val_r, CROSS_SPLIT_THR)
    hv_all = drop_similar(X, rows_of(HV), train_r + val_r + test_r, CROSS_SPLIT_THR)
    hv_r, seen = [], {}
    for ci in hv_all:                       # trim every hv family to exactly its target
        fi = cands[ci][0]
        if seen.get(fi, 0) < FAMILIES[fi]["target"]:
            seen[fi] = seen.get(fi, 0) + 1
            hv_r.append(ci)

    # 5) add noise, build DataFrames
    def to_df(rows, tag):
        data = []
        for ci in rows:
            fi, text = cands[ci]
            f = FAMILIES[fi]
            rec = {"id": "", "complaint_text": noisify(text, rng)}
            rec.update({lb: int(lb in f["labels"]) for lb in LABELS})
            rec.update({"source": "synthetic", "template_family": f["name"]})
            data.append(rec)
        df = pd.DataFrame(data).sample(frac=1, random_state=args.seed).reset_index(drop=True)
        df["id"] = [f"RS-{tag}-{i + 1:04d}" for i in range(len(df))]
        return df

    dfs = {"train": to_df(train_r, "TRAIN"), "val": to_df(val_r, "VAL"), "test": to_df(test_r, "TEST"),
           "hand_verified_test": to_df(hv_r, "HV")}
    dfs["hand_verified_test"]["verified"] = ""   # reviewer fills in: yes / corrected

    for name, df in dfs.items():
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    main_df = pd.concat([dfs[s].assign(split=s) for s in ("train", "val", "test")], ignore_index=True)
    main_df.to_csv(out / "all_main.csv", index=False, encoding="utf-8")
    write_datasheet(out / "DATASHEET.md", dfs, args.seed)

    # 6) report + hard checks
    print("\nRows per split:", {k: len(v) for k, v in dfs.items()})
    counts = main_df[LABELS].sum()
    print("\nExamples per label (train+val+test):")
    print(counts.to_string())
    fam_sets = {k: set(v["template_family"]) for k, v in dfs.items()}
    ks = list(fam_sets)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            assert not (fam_sets[ks[i]] & fam_sets[ks[j]]), f"LEAKAGE between {ks[i]} and {ks[j]}"
    print("\nOK: no template_family appears in more than one split.")
    if (counts < MIN_PER_LABEL).any():
        print(f"ERROR: some label has fewer than {MIN_PER_LABEL} examples")
        sys.exit(1)
    if len(dfs["hand_verified_test"]) != 150:
        print(f"WARNING: hand-verified set has {len(dfs['hand_verified_test'])} rows, expected 150")
    print(f"OK: every label has >= {MIN_PER_LABEL} examples. Files written to {out}")


if __name__ == "__main__":
    main()
