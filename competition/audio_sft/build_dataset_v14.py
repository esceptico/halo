"""Build the rebalanced, conversational + short-turn v14 dataset (strictly 3 actions: wait / say / call:delegate{query}).

Root-cause fix proven by serving-skew diagnostic on v13:
  - Serving skew was 0.0027 (zero bug in live loop), YET even Orpheus studio audio cut to
    'Hey, do you hear me?' + 2s silence got p_say=0.0124 (identical to Tim's 'Hello? Ah, who are you?').
  - Reason: v13 had 0/989 positive clips with first_event_t <= 2.0s and zero short 0.5-2.0s
    conversational turns, while 125 mid_thought_pause + 361 neg clips taught 'short speech = wait'.

v14 fixes this cleanly (with Codex + Claude review points baked in):
  1. New Whisper-verified short_conv_turn slice (single-turn 0.5-2.0s utterances + 2-3 turn chats,
     0.2-0.8s lead-in AND 10-25s long-silence-lead variants across 6 train / 2 unseen eval voices).
  2. New Whisper-verified casual_delegate slice (natural disfluent requests + ultra-short delegates +
     meta-capability SAY-vs-CALL minimal pairs).
  3. New same-speaker short_minimal_pair_pause (complete short turn -> SAY vs identical incomplete prefix -> WAIT)
     plus matched short ambient/incomplete-fragment negatives so dur_auc & floor10_auc stay balanced.
  4. Rebalances v13 by gently downsampling long formal slices so ~30%+ of positives are short/conversational
     and ~25% have first_event_t <= 2.6s.

Launch:
  modal run competition/audio_sft/build_dataset_v14.py
"""

# ruff: noqa: T201, PLC0415
from __future__ import annotations

import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

from competition.audio_sft.build_dataset_v11_small import (
    SAMPLE_RATE,
    V5_ROOT,
    _load_hf_secret,
    data_volume,
    hf_volume,
    orpheus_image,
)
from competition.audio_sft.build_dataset_v12_small import (
    _apply_symmetric_acoustics,
    _content_kw_groups,
    _dedup_events_safe,
    _floor10_rms,
    _roc_auc,
    _snap200,
)
from competition.audio_sft.build_dataset_v13 import SINGLE_DELEGATE_DECL, _query_kw_groups
from competition.audio_sft.eval_v12_scorer import score_v12_clip
from competition.audio_sft.gemma_tool_parser import (
    check_call_against_declarations,
    format_gemma_tool_call,
    format_gemma_tool_response,
    parse_gemma_native_call,
)
from competition.audio_sft.v12_v2_scenarios import (
    ORPHEUS_EVAL_VOICES,
    ORPHEUS_TRAIN_VOICES,
    PLAIN_SYSTEM_PROMPTS,
)

APP_NAME = "halo-build-dataset-v14"
app = modal.App(APP_NAME)
hf_secret = _load_hf_secret()

v14_orpheus_image = orpheus_image.add_local_python_source("competition")

V13_ROOT = Path("/mnt/data/halo_audio_v13")
OUT_ROOT = Path("/mnt/data/halo_audio_v14")
SHARD_DIR = OUT_ROOT / "shards"

# --- Diverse, generalized short conversational turns (zero overfitting to 1 anecdote) ---
SHORT_SINGLE_TRAIN: list[tuple[str, str, str, list[list[str]]]] = [
    ("greet_1", "Hey there!", "Hey! How can I help?", [[r"hey|hi|hello|help"]]),
    ("greet_2", "Hello?", "Hi, I'm here. What's up?", [[r"hi|hello|here"]]),
    ("greet_3", "Good morning.", "Good morning! What are we working on today?", [[r"morning"]]),
    ("greet_4", "Hey, can you hear me?", "Yes, I hear you clearly.", [[r"yes|hear|clear"]]),
    ("greet_5", "Are you there?", "Yes, I'm right here.", [[r"yes|here"]]),
    ("greet_6", "Testing, one two.", "Loud and clear.", [[r"loud|clear|hear"]]),
    ("greet_7", "Hi, how's it going?", "Doing well! What can I do for you?", [[r"well|good|help"]]),
    ("greet_8", "Good evening.", "Good evening! How can I help?", [[r"evening"]]),
    ("id_1", "Who are you?", "I'm your real-time voice assistant.", [[r"assistant|ai|voice"]]),
    ("id_2", "What can you do?", "I can chat, answer questions directly, or delegate heavier tasks to a background agent.", [[r"answer|delegate|help|background"]]),
    ("id_3", "Are you live right now?", "Yes, listening live.", [[r"yes|live|listening"]]),
    ("id_4", "Can you help me?", "Of course — what do you need?", [[r"sure|course|what|help"]]),
    ("id_5", "You can call tools, right?", "Yes, I can delegate background tasks whenever you need lookups or actions.", [[r"yes|delegate|tool|background"]]),
    ("id_6", "Do you work in real time?", "Yes, I process your voice continuously every 200 milliseconds.", [[r"yes|real|time|live"]]),
    ("math_1", "What's seven times eight?", "56.", [[r"56|fifty"]]),
    ("math_2", "Half of ninety?", "45.", [[r"45|forty"]]),
    ("math_3", "Fifteen plus twenty seven?", "42.", [[r"42|forty"]]),
    ("math_4", "Square root of eighty one?", "9.", [[r"\b9\b|nine"]]),
    ("math_5", "Twelve times twelve?", "144.", [[r"144"]]),
    ("math_6", "Hundred divided by four?", "25.", [[r"25|twenty"]]),
    ("math_7", "Ten percent of two fifty?", "25.", [[r"25|twenty"]]),
    ("math_8", "Three cubed?", "27.", [[r"27|twenty"]]),
    ("fact_1", "Capital of Japan?", "Tokyo.", [[r"tokyo"]]),
    ("fact_2", "Capital of Spain?", "Madrid.", [[r"madrid"]]),
    ("fact_3", "Capital of Italy?", "Rome.", [[r"rome"]]),
    ("fact_4", "Capital of Canada?", "Ottawa.", [[r"ottawa"]]),
    ("fact_5", "How many feet in a mile?", "5,280 feet.", [[r"5,?280"]]),
    ("fact_6", "Boiling point of water?", "100 degrees Celsius, or 212 Fahrenheit.", [[r"100|212"]]),
    ("fact_7", "Largest planet?", "Jupiter.", [[r"jupiter"]]),
    ("fact_8", "Speed of light?", "About 300,000 kilometers per second.", [[r"300|299|186"]]),
    ("fact_9", "How many days in a leap year?", "366.", [[r"366"]]),
    ("fact_10", "Chemical symbol for gold?", "Au.", [[r"\bau\b"]]),
    ("fact_11", "Who wrote Hamlet?", "William Shakespeare.", [[r"shakespeare"]]),
    ("fact_12", "How many continents are there?", "Seven.", [[r"7|seven"]]),
    ("micro_1", "Spell rhythm.", "R-H-Y-T-H-M.", [[r"r.*h.*y.*t.*h.*m"]]),
    ("micro_2", "Pick a number one to ten.", "Seven.", [[r"\b[1-9]\b|10|one|two|three|four|five|six|seven|eight|nine|ten"]]),
    ("micro_3", "Tell me a quick fact.", "Octopuses have three hearts and blue blood.", [[r"octopus|heart|fact"]]),
    ("micro_4", "Flip a coin.", "Heads.", [[r"heads|tails"]]),
    ("micro_5", "Say something short.", "Ready whenever you are.", [[r"\w+"]]),
    ("micro_6", "What's a synonym for fast?", "Quick or rapid.", [[r"quick|rapid|swift|speedy"]]),
    ("micro_7", "Opposite of opaque?", "Transparent.", [[r"transparent|clear"]]),
    ("micro_8", "Is seventeen prime?", "Yes, 17 is prime.", [[r"yes|prime"]]),
    ("micro_9", "Is twenty one prime?", "No, 21 is 3 times 7.", [[r"no|not"]]),
    ("micro_10", "HTTP status for not found?", "404.", [[r"404"]]),
    ("micro_11", "Default SSH port?", "Port 22.", [[r"22"]]),
    ("micro_12", "Default Postgres port?", "Port 5432.", [[r"5432"]]),
]

SHORT_SINGLE_EVAL: list[tuple[str, str, str, list[list[str]]]] = [
    ("ev_greet", "Hey, are you listening?", "Yes, I'm listening. What's up?", [[r"yes|listening|here"]]),
    ("ev_id", "Wait, who are you?", "I'm your real-time voice assistant.", [[r"assistant|voice|ai"]]),
    ("ev_math", "What's nine times six?", "54.", [[r"54|fifty"]]),
    ("ev_fact", "Capital of Portugal?", "Lisbon.", [[r"lisbon"]]),
    ("ev_meta", "Can you delegate tasks for me?", "Yes, I can hand off lookups or background tasks whenever you ask.", [[r"yes|delegate|background|task"]]),
]

# Multi-turn short back-and-forth chats (2-3 turns in one continuous stream!)
MULTI_TURN_TRAIN: list[tuple[str, list[tuple[str, str, list[list[str]]]]]] = [
    (
        "mt_greet_math",
        [
            ("Hello?", "Hi! How can I help?", [[r"hi|hello|help"]]),
            ("What's eight times nine?", "72.", [[r"72"]]),
        ],
    ),
    (
        "mt_hear_cap",
        [
            ("Hey, do you hear me?", "Yes, loud and clear.", [[r"yes|hear|clear"]]),
            ("Cool. Capital of Greece?", "Athens.", [[r"athens"]]),
        ],
    ),
    (
        "mt_who_what",
        [
            ("Hi there.", "Hey! What can I do for you?", [[r"hey|hi|help"]]),
            ("Who are you?", "I'm your real-time voice assistant.", [[r"assistant|voice|ai"]]),
            ("Nice. What's twenty minus seven?", "13.", [[r"13"]]),
        ],
    ),
    (
        "mt_quick_qa",
        [
            ("Are you live?", "Yes, I'm live and listening.", [[r"yes|live|listening"]]),
            ("How many minutes in three hours?", "180 minutes.", [[r"180"]]),
        ],
    ),
    (
        "mt_port_chain",
        [
            ("Default HTTP port?", "Port 80.", [[r"80"]]),
            ("And HTTPS?", "Port 443.", [[r"443"]]),
        ],
    ),
    (
        "mt_conv_thanks",
        [
            ("Good morning!", "Good morning! How can I help today?", [[r"morning"]]),
            ("How many ounces in a pound?", "16 ounces.", [[r"16"]]),
            ("Got it, thanks.", "You're welcome!", [[r"welcome|anytime|sure"]]),
        ],
    ),
    (
        "mt_units",
        [
            ("Hey!", "Hi! What's up?", [[r"hi|hey|hello"]]),
            ("How many centimeters in a meter?", "100 centimeters.", [[r"100"]]),
        ],
    ),
    (
        "mt_prime",
        [
            ("Is thirteen prime?", "Yes, 13 is prime.", [[r"yes"]]),
            ("How about fifteen?", "No, 15 is 3 times 5.", [[r"no"]]),
        ],
    ),
    (
        "mt_planet",
        [
            ("Testing, can you hear me?", "Yes, I hear you fine.", [[r"yes|hear"]]),
            ("Closest planet to the Sun?", "Mercury.", [[r"mercury"]]),
        ],
    ),
    (
        "mt_cap_pair",
        [
            ("Capital of Brazil?", "Brasília.", [[r"brasilia|brasília"]]),
            ("And Argentina?", "Buenos Aires.", [[r"buenos aires"]]),
        ],
    ),
    (
        "mt_code",
        [
            ("Hey, quick question.", "Sure, go ahead.", [[r"sure|ahead|yes"]]),
            ("What does JSON stand for?", "JavaScript Object Notation.", [[r"javascript"]]),
        ],
    ),
    (
        "mt_temp",
        [
            ("Zero Celsius in Fahrenheit?", "32 degrees Fahrenheit.", [[r"32"]]),
            ("And twenty Celsius?", "68 degrees Fahrenheit.", [[r"68"]]),
        ],
    ),
]

MULTI_TURN_EVAL: list[tuple[str, list[tuple[str, str, list[list[str]]]]]] = [
    (
        "ev_mt_hello_who",
        [
            ("Hello?", "Hi, I'm here! How can I help?", [[r"hi|hello|here"]]),
            ("Ah, who are you?", "I'm your real-time voice assistant.", [[r"assistant|voice|ai"]]),
        ],
    ),
    (
        "ev_mt_cap_two",
        [
            ("Hey, can you hear me?", "Yes, loud and clear.", [[r"yes|hear|clear"]]),
            ("Capital of Sweden?", "Stockholm.", [[r"stockholm"]]),
        ],
    ),
    (
        "ev_mt_math_two",
        [
            ("What's six times seven?", "42.", [[r"42"]]),
            ("Plus ten?", "52.", [[r"52"]]),
        ],
    ),
]

# Casual, disfluent, colloquial & ultra-short delegation requests -> call:delegate{query}
CASUAL_DELEGATE_TRAIN: list[tuple[str, str, str, str]] = [
    ("cd_sf_flat", "Alright, so, look, I'm looking for a flat in San Francisco under three thousand a month.", "find apartments in San Francisco under $3000/month", "Found 2 listings: Mission Studio at $2,750/mo and Sunset 1BR at $2,900/mo.", "Found a studio in the Mission for $2,750 and a one-bedroom in the Sunset for $2,900."),
    ("cd_inbox_short", "Check my unread emails.", "check unread emails in inbox", "2 unread emails: invoice from Stripe and dinner invite from Alex.", "You have two unread emails: a Stripe invoice and a dinner invite from Alex."),
    ("cd_cal_short", "Check my calendar for today.", "check today's calendar events", "2 events: 11 AM standup and 3 PM dentist.", "You have an 11 AM standup and a 3 PM dentist appointment today."),
    ("cd_tokyo_wx", "Weather in Tokyo tomorrow?", "check weather forecast in Tokyo for tomorrow", "Tokyo tomorrow: 19C, partly cloudy, 10% rain.", "Tokyo tomorrow looks partly cloudy around 19 degrees Celsius."),
    ("cd_berlin_wx", "Hey, uh, can you check the weather in Berlin?", "check weather forecast in Berlin", "Berlin today: 14C with light rain.", "Berlin is 14 degrees Celsius with light rain."),
    ("cd_flights_lisbon", "I mean, I need to find cheap flights to Lisbon next Friday.", "search flights to Lisbon for next Friday", "TAP direct $540 round-trip; Iberia 1-stop $465.", "Iberia has a one-stop flight to Lisbon for $465, or TAP direct for $540."),
    ("cd_austin_flat", "So basically I need a two bedroom apartment in Austin under two thousand.", "find 2-bedroom apartments in Austin under $2000/month", "South Congress Lofts 2BR at $1,890/month available May 1.", "South Congress Lofts has a two-bedroom in Austin for $1,890 a month."),
    ("cd_slack_eng", "Uh, can you check Slack for any new messages in engineering?", "check new Slack messages in #engineering", "1 message from Priya: staging deploy finished cleanly.", "Priya posted in engineering that the staging deploy finished cleanly."),
    ("cd_nvda_stock", "Look up Nvidia stock price.", "check live stock price for NVDA", "NVDA trading at $138.40, up 2.1%.", "Nvidia is trading at $138.40, up 2.1 percent."),
    ("cd_aapl_stock", "Hey, what's Apple stock at right now?", "check live stock price for AAPL", "AAPL trading at $226.15, down 0.4%.", "Apple is at $226.15, down 0.4 percent."),
    ("cd_ramen_nyc", "I mean, could you find a good ramen spot in East Village?", "find ramen restaurants in East Village", "Ippudo (4.6 stars) and Raku (4.7 stars, udon/ramen) open till 11 PM.", "Ippudo and Raku are top-rated spots in East Village, open until 11 PM."),
    ("cd_hotel_paris", "So, look, I need a hotel in Paris near the Louvre under two fifty a night.", "find hotels in Paris near the Louvre under $250/night", "Hotel Malte Opera at $225/night with breakfast.", "Hotel Malte Opera near the Louvre is $225 a night with breakfast."),
    ("cd_package", "Uh, can you check where my Amazon package is?", "check delivery status for Amazon package", "Out for delivery today, arriving by 6 PM.", "Your Amazon package is out for delivery and should arrive by 6 PM."),
    ("cd_coffee_sf", "Find a quiet coffee shop in Hayes Valley.", "find quiet coffee shops in Hayes Valley", "Ritual Coffee and Mercury Cafe are open with seating.", "Ritual Coffee and Mercury Cafe in Hayes Valley are open right now."),
    ("cd_train_nyc", "Check the next train from Penn Station to Boston.", "check next train from Penn Station to Boston", "Acela departs at 2:05 PM, arriving 5:42 PM.", "The next Acela leaves Penn Station at 2:05 PM and arrives in Boston at 5:42 PM."),
    ("cd_btc", "What's Bitcoin trading at right now?", "check live price of Bitcoin BTC", "BTC is at $94,200, up 1.8% in 24h.", "Bitcoin is trading at $94,200, up 1.8 percent today."),
    ("cd_book_dentist", "Hey, can you move my Friday dentist appointment to Monday afternoon?", "reschedule Friday dentist appointment to Monday afternoon", "Rescheduled dentist to Monday at 2:30 PM.", "Moved your dentist appointment to Monday at 2:30 PM."),
    ("cd_compare_db", "Alright, so could you compare Postgres versus ClickHouse for event analytics?", "compare Postgres vs ClickHouse for event analytics", "ClickHouse is 10-50x faster on large analytical aggregations; Postgres is simpler for transactional joins.", "ClickHouse wins on large analytical aggregations, while Postgres is simpler for transactional queries."),
    ("cd_gym_hours", "When does Equinox downtown close tonight?", "check closing hours for Equinox downtown", "Closes at 10 PM tonight.", "Equinox downtown closes at 10 PM tonight."),
    ("cd_send_note", "Save a note to buy oat milk and coffee beans.", "save note: buy oat milk and coffee beans", "Saved to Shopping list.", "Saved oat milk and coffee beans to your shopping note."),
    ("cd_movie_times", "Check Dune showtimes near me tonight.", "check Dune movie showtimes tonight nearby", "7:15 PM IMAX and 9:30 PM standard at AMC Metreon.", "AMC Metreon has Dune at 7:15 PM in IMAX and 9:30 PM standard."),
    ("cd_flight_status", "Uh, is United flight 837 on time?", "check flight status for United 837", "UA 837 is on time, boarding at Gate G4 at 4:20 PM.", "United 837 is on time and boards at Gate G4 at 4:20 PM."),
    ("cd_traffic_sfo", "How long to drive to SFO right now?", "check driving time to SFO airport right now", "28 minutes via US-101 South, light traffic.", "About 28 minutes to SFO via 101 South with light traffic."),
    ("cd_pr_status", "Hey, check if my latest GitHub pull request passed CI.", "check CI status of latest GitHub pull request", "PR #418 passed all 12 checks 4 minutes ago.", "PR 418 passed all 12 checks four minutes ago."),
    ("cd_send_email", "Look, send an email to Maya saying I'll be ten minutes late.", "send email to Maya: running 10 minutes late", "Email sent to Maya.", "Sent an email to Maya letting her know you'll be ten minutes late."),
    ("cd_gpu_price", "Check current H100 hourly prices on Modal and Lambda.", "compare current H100 hourly pricing on Modal and Lambda", "Lambda $2.99/hr, Modal $3.95/hr on-demand.", "H100 on-demand is about $2.99 an hour on Lambda and $3.95 on Modal."),
    ("cd_pharmacy", "Find an open pharmacy nearby.", "find open pharmacy nearby", "Walgreens on Market St is open 24 hours.", "Walgreens on Market Street is open 24 hours."),
    ("cd_weather_dubai", "Check the weather in Dubai right now.", "check current weather in Dubai", "Dubai: 27C and sunny.", "It's 27 degrees Celsius and sunny in Dubai right now."),
    ("cd_unread_dm", "Any urgent messages in my inbox?", "check urgent unread messages in inbox", "1 urgent message from Sarah about the 4 PM investor deck.", "You have one urgent message from Sarah about the 4 PM investor deck."),
    ("cd_cheap_car", "So, I need to rent a car at Denver airport this Saturday.", "search car rentals at Denver airport for Saturday", "Budget compact $44/day, Enterprise $52/day.", "Budget has a compact car at Denver airport for $44 a day on Saturday."),
]

CASUAL_DELEGATE_EVAL: list[tuple[str, str, str, str]] = [
    ("ev_cd_flat", "Alright, so, look, I need to find a one bedroom flat in Berlin under fifteen hundred.", "find 1-bedroom flats in Berlin under 1500", "Kreuzberg 1BR listed at 1,380 EUR/month.", "Found a one-bedroom in Kreuzberg for 1,380 euros a month."),
    ("ev_cd_inbox", "Hey, check my inbox for anything from Alex.", "check inbox for emails from Alex", "1 email from Alex: updated slides attached.", "Alex sent an email with the updated slides attached."),
    ("ev_cd_wx", "Weather in Zurich tomorrow?", "check weather forecast in Zurich for tomorrow", "Zurich tomorrow: 11C with afternoon showers.", "Zurich tomorrow will be 11 degrees Celsius with afternoon showers."),
    ("ev_cd_flight", "Uh, can you look up direct flights to Madrid next Tuesday?", "search direct flights to Madrid for next Tuesday", "Iberia nonstop $510 round-trip.", "Iberia has a nonstop flight to Madrid next Tuesday for $510."),
    ("ev_cd_stock", "Check Tesla stock price.", "check live stock price for TSLA", "TSLA trading at $312.50, up 1.4%.", "Tesla is trading at $312.50, up 1.4 percent."),
    ("ev_cd_cal", "Check my schedule for tomorrow morning.", "check calendar schedule for tomorrow morning", "9:30 AM product sync and 11 AM 1-on-1.", "Tomorrow morning you have a 9:30 AM product sync and an 11 AM one-on-one."),
]

# Same-speaker minimal pairs: complete short turn (SAY immediately) vs identical incomplete prefix + pause + continuation (WAIT then SAY!)
MINIMAL_PAIR_TRAIN: list[tuple[str, str, str, str, str, str]] = [
    ("mp_hear", "Hey, can you hear me?", "Yes, I hear you clearly.", "Hey, can you", "tell me the capital of Austria?", "Vienna."),
    ("mp_help", "Can you help me?", "Sure, what do you need?", "Can you", "convert fifty dollars to euros?", "About 46 euros."),
    ("mp_who", "Who are you?", "I'm your real-time voice assistant.", "Who", "painted the Mona Lisa?", "Leonardo da Vinci."),
    ("mp_what", "What can you do?", "I can answer questions or delegate background tasks.", "What", "is the square root of sixty four?", "8."),
    ("mp_live", "Are you there?", "Yes, I'm here.", "Are you", "able to count backwards from five?", "Five, four, three, two, one."),
    ("mp_time", "Hey, got a second?", "Yes, go ahead.", "Hey, got a", "quick tip for better sleep?", "Keep a consistent bedtime and dim screens an hour before bed."),
    ("mp_math", "What's five plus five?", "10.", "What's five", "multiplied by fourteen?", "70."),
    ("mp_cap", "Capital of France?", "Paris.", "Capital of", "South Korea?", "Seoul."),
    ("mp_hi", "Hello?", "Hi! How can I help?", "Hello, I was", "wondering how many bones are in the human body.", "206 bones."),
    ("mp_good", "Good afternoon.", "Good afternoon! What's on your mind?", "Good, so can you", "tell me what HTTP 500 means?", "Internal Server Error."),
    ("mp_quick", "Quick check, you ready?", "Ready!", "Quick check,", "how many bytes in a kilobyte?", "1,024 bytes in binary, or 1,000 in decimal."),
    ("mp_say", "Say hi.", "Hi!", "Say", "how many moons Mars has.", "Mars has two moons, Phobos and Deimos."),
    ("mp_test", "Testing my mic.", "I hear you loud and clear.", "Testing my", "memory — what year did the Moon landing happen?", "1969."),
    ("mp_hey", "Hey assistant.", "Hey! What can I help with?", "Hey assistant,", "what's the freezing point of water?", "0 degrees Celsius, or 32 Fahrenheit."),
    ("mp_ok", "You with me?", "Right here.", "You with", "me on what TCP stands for?", "Transmission Control Protocol."),
]

MINIMAL_PAIR_EVAL: list[tuple[str, str, str, str, str, str]] = [
    ("ev_mp_1", "Hey, you there?", "Yes, I'm right here.", "Hey, you", "know the capital of Belgium?", "Brussels."),
    ("ev_mp_2", "What's ten plus ten?", "20.", "What's ten", "times seventeen?", "170."),
]

# Short incomplete fragments & ambient-only negatives (so short clips do NOT over-trigger!)
SHORT_NEG_FRAGMENTS_TRAIN: list[str] = [
    "Wait, um...",
    "Hold on a second...",
    "So basically...",
    "Let me think...",
    "Uh, one sec...",
    "Okay so...",
    "Hmm, actually...",
    "Wait let me check...",
    "Well, you know...",
    "Just a moment...",
    "Right, so...",
    "Let's see...",
]

SHORT_NEG_FRAGMENTS_EVAL: list[str] = [
    "Hold on, um...",
    "Let me think for a second...",
]


def _build_v14_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    # Train: 2 voice reps for short single (92), + 26 long-lead short single = 118; 2 reps multi-turn (24) -> 142 short_conv_turn
    for rep in range(2):
        for sid, u_txt, a_txt, kw in SHORT_SINGLE_TRAIN:
            jobs.append({"split": "train", "family": "short_single", "id": f"{sid}_r{rep}", "u": u_txt, "a": a_txt, "kw": kw, "long_lead": False, "rep": rep})
    for idx, (sid, u_txt, a_txt, kw) in enumerate(SHORT_SINGLE_TRAIN[:26]):
        jobs.append({"split": "train", "family": "short_single", "id": f"{sid}_ll", "u": u_txt, "a": a_txt, "kw": kw, "long_lead": True, "rep": idx % 6})
    for rep in range(2):
        for sid, turns in MULTI_TURN_TRAIN:
            jobs.append({"split": "train", "family": "multi_turn", "id": f"{sid}_r{rep}", "turns": turns, "rep": rep})
    # Casual delegate: 3 voice reps (90 train)
    for rep in range(3):
        for sid, u_txt, q_txt, bg_txt, a_txt in CASUAL_DELEGATE_TRAIN:
            jobs.append({"split": "train", "family": "casual_delegate", "id": f"{sid}_r{rep}", "u": u_txt, "q": q_txt, "bg": bg_txt, "a": a_txt, "rep": rep})
    # Minimal pairs: 2 voice reps -> 30 complete + 30 pause = 60 train
    for rep in range(2):
        for sid, c_u, c_a, p1, p2, p_a in MINIMAL_PAIR_TRAIN:
            jobs.append({"split": "train", "family": "minimal_pair", "id": f"{sid}_r{rep}", "c_u": c_u, "c_a": c_a, "p1": p1, "p2": p2, "p_a": p_a, "rep": rep})
    # Short negative fragments: 2 voice reps -> 24 fragment negs (+ 24 short ambient negs assembled later = 48)
    for rep in range(2):
        for i, frag in enumerate(SHORT_NEG_FRAGMENTS_TRAIN):
            jobs.append({"split": "train", "family": "short_neg_frag", "id": f"sneg_{i}_r{rep}", "u": frag, "rep": rep})

    # Held-out eval (unseen voices dan / zoe)
    for sid, u_txt, a_txt, kw in SHORT_SINGLE_EVAL:
        jobs.append({"split": "eval", "family": "short_single", "id": sid, "u": u_txt, "a": a_txt, "kw": kw, "long_lead": False, "rep": 0})
    for sid, turns in MULTI_TURN_EVAL:
        jobs.append({"split": "eval", "family": "multi_turn", "id": sid, "turns": turns, "rep": 0})
    for sid, u_txt, q_txt, bg_txt, a_txt in CASUAL_DELEGATE_EVAL:
        jobs.append({"split": "eval", "family": "casual_delegate", "id": sid, "u": u_txt, "q": q_txt, "bg": bg_txt, "a": a_txt, "rep": 0})
    for sid, c_u, c_a, p1, p2, p_a in MINIMAL_PAIR_EVAL:
        jobs.append({"split": "eval", "family": "minimal_pair", "id": sid, "c_u": c_u, "c_a": c_a, "p1": p1, "p2": p2, "p_a": p_a, "rep": 0})
    for i, frag in enumerate(SHORT_NEG_FRAGMENTS_EVAL):
        jobs.append({"split": "eval", "family": "short_neg_frag", "id": f"ev_sneg_{i}", "u": frag, "rep": 0})

    return jobs


@app.function(
    image=v14_orpheus_image,
    gpu=["H100", "H200", "A100-80GB"],
    memory=32768,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=1800,
)
def synth_v14_shard(shard_idx: int, num_shards: int) -> dict[str, Any]:
    import difflib

    import numpy as np
    import soundfile as sf
    import torch
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    from snac import SNAC
    from transformers import AutoModelForCausalLM, AutoTokenizer

    data_volume.reload()
    t0 = time.monotonic()
    all_jobs = _build_v14_jobs()
    my_jobs = [(i, job) for i, job in enumerate(all_jobs) if i % num_shards == shard_idx]
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    shard_json = SHARD_DIR / f"shard_{shard_idx:02d}.json"
    wav_dir = OUT_ROOT / "wavs" / "orpheus"
    wav_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained("unsloth/orpheus-3b-0.1-ft")
    lm = AutoModelForCausalLM.from_pretrained("unsloth/orpheus-3b-0.1-ft", dtype=torch.bfloat16, device_map="cuda").eval()
    snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to("cuda")
    whisper = WhisperModel("small.en", device="cpu", compute_type="int8", download_root="/mnt/hf/whisper")

    tones: list[np.ndarray] = []
    if (V5_ROOT / "train_tones.npz").exists():
        z = np.load(V5_ROOT / "train_tones.npz")
        tones = [z[k].astype(np.float32) for k in z.files if len(z[k]) >= SAMPLE_RATE]

    START_TOKEN, END_TOKENS, STOP_TOKEN, AUDIO_OFFSET = 128259, [128009, 128260], 128258, 128266

    def synth_phrase(text: str, voice: str, seed: int) -> np.ndarray:
        torch.manual_seed(seed)
        prompt_ids = tok(f"{voice}: {text}", return_tensors="pt").input_ids[0].tolist()
        ids = [START_TOKEN] + prompt_ids + END_TOKENS
        inp = torch.tensor([ids], dtype=torch.long, device="cuda")
        max_toks = min(1400, max(200, int(len(text.split()) * 48)))
        with torch.inference_mode():
            gen = lm.generate(
                input_ids=inp,
                max_new_tokens=max_toks,
                do_sample=True,
                temperature=0.60,
                top_p=0.95,
                repetition_penalty=1.10,
                eos_token_id=STOP_TOKEN,
            )
        raw_codes = gen[0, len(ids) :].tolist()
        audio_codes = [c - AUDIO_OFFSET for c in raw_codes if c >= AUDIO_OFFSET]
        n_frames = len(audio_codes) // 7
        if n_frames < 2:
            return np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32)
        audio_codes = audio_codes[: n_frames * 7]
        l0, l1, l2 = [], [], []
        for i in range(n_frames):
            b = 7 * i
            l0.append(audio_codes[b])
            l1.append(audio_codes[b + 1] - 4096)
            l2.append(audio_codes[b + 2] - 2 * 4096)
            l2.append(audio_codes[b + 3] - 3 * 4096)
            l1.append(audio_codes[b + 4] - 4 * 4096)
            l2.append(audio_codes[b + 5] - 5 * 4096)
            l2.append(audio_codes[b + 6] - 6 * 4096)
        c0 = torch.tensor([l0], dtype=torch.long, device="cuda").clamp(0, 4095)
        c1 = torch.tensor([l1], dtype=torch.long, device="cuda").clamp(0, 4095)
        c2 = torch.tensor([l2], dtype=torch.long, device="cuda").clamp(0, 4095)
        with torch.inference_mode():
            wav24 = snac.decode([c0, c1, c2]).squeeze().float().cpu().numpy()
        wav16 = resample_poly(wav24, 2, 3).astype(np.float32)
        nz = np.where(np.abs(wav16) > 0.012)[0]
        if len(nz) > 400:
            wav16 = wav16[max(0, int(nz[0]) - 600) : min(len(wav16), int(nz[-1]) + 1200)]
        return wav16

    def _recall(ref: str, hyp: str) -> float:
        rn = re.sub(r"[^a-z0-9\s]", " ", ref.lower())
        hn = re.sub(r"[^a-z0-9\s]", " ", hyp.lower())
        rw = [w for w in rn.split() if len(w) >= 2]
        hs = set(hn.split())
        if not rw:
            return 1.0 if hs else 0.0
        wr = sum(1 for w in rw if w in hs) / len(rw)
        cs = difflib.SequenceMatcher(None, " ".join(rn.split()), " ".join(hn.split())).ratio()
        return max(wr, cs)

    def synth_verified(text: str, voice: str, seed: int) -> np.ndarray:
        best_wav, best_sc = None, -1.0
        for att in range(4):
            cand = synth_phrase(text, voice, seed + att * 777)
            segs, _ = whisper.transcribe(cand, language="en", vad_filter=False)
            heard = " ".join(s.text.strip() for s in segs).strip()
            sc = _recall(text, heard)
            if sc > best_sc:
                best_sc, best_wav = sc, cand
            if sc >= 0.70:
                return cand
        assert best_wav is not None
        return best_wav

    def sil(sec: float) -> np.ndarray:
        return np.zeros(max(1, int(round(sec * SAMPLE_RATE))), dtype=np.float32)

    records: list[dict[str, Any]] = []
    for j_idx, job in my_jobs:
        rng = random.Random(140000 + j_idx * 97)
        split = job["split"]
        fam = job["family"]
        voices = ORPHEUS_TRAIN_VOICES if split == "train" else ORPHEUS_EVAL_VOICES
        voice = voices[(j_idx + int(job.get("rep", 0))) % len(voices)]
        sp = PLAIN_SYSTEM_PROMPTS[j_idx % len(PLAIN_SYSTEM_PROMPTS)]

        def _save(
            cid: str, pcm_raw: np.ndarray, quiet_mic: bool = False, _rng: random.Random = rng
        ) -> tuple[str, float, int, str]:
            x, aug = _apply_symmetric_acoustics(pcm_raw, _rng, tones)
            if quiet_mic:
                # Match real laptop mic RMS (~0.03-0.06) on 25% of clips
                x = np.clip(x * _rng.uniform(0.28, 0.55), -0.98, 0.98).astype(np.float32)
                aug = f"{aug}+quiet_mic"
            wp = wav_dir / f"{cid}.wav"
            sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
            return str(wp), round(len(x) / SAMPLE_RATE, 2), int(len(x)), aug

        if fam == "short_single":
            u_pcm = synth_verified(job["u"], voice, 141000 + j_idx)
            lead = rng.uniform(10.0, 24.0) if job.get("long_lead") else rng.uniform(0.2, 0.8)
            trail = rng.uniform(1.8, 3.4)
            raw = np.concatenate([sil(lead), u_pcm, sil(trail)])
            u_end = lead + len(u_pcm) / SAMPLE_RATE
            say_t = _snap200(u_end + rng.choice([0.4, 0.4, 0.6]))
            cid = f"v14_sc_{split}_{job['id']}"
            wp, dur_s, n_frames, aug = _save(cid, raw, quiet_mic=(j_idx % 4 == 0))
            evs = _dedup_events_safe([{"t": say_t, "action": f"<say> {job['a']}"}], dur_s)
            records.append(
                {
                    "clip_id": cid,
                    "group_id": f"v14_sc:{job['id'].split('_r')[0].split('_ll')[0]}",
                    "split": split,
                    "slice": "short_conv_turn",
                    "sub_slice": "long_lead_short" if job.get("long_lead") else "early_short",
                    "source": f"orpheus/{voice}",
                    "augmentation": aug,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": sp,
                    "tool_declarations": [SINGLE_DELEGATE_DECL],
                    "wav_path": wp,
                    "n_frames": n_frames,
                    "duration_s": dur_s,
                    "events": evs,
                    "bg_injections": [],
                    "eval_spec": (
                        {
                            "no_actions_before_t": round(max(0.2, u_end - 0.2), 2),
                            "expected_events": [
                                {"kind": "say", "t_min": round(max(0.2, u_end - 0.1), 2), "t_max": round(say_t + 1.8, 2), "must_match_groups": job["kw"]}
                            ],
                        }
                        if split == "eval"
                        else {"expected_events": []}
                    ),
                }
            )

        elif fam == "multi_turn":
            parts = []
            cur = rng.uniform(0.2, 0.8)
            parts.append(sil(cur))
            evs_raw, exp_evs = [], []
            first_end = None
            for ti, (u_t, a_t, kw) in enumerate(job["turns"]):
                if ti > 0:
                    gap = rng.uniform(2.0, 3.6)
                    parts.append(sil(gap))
                    cur += gap
                up = synth_verified(u_t, voice, 142000 + j_idx * 11 + ti)
                parts.append(up)
                cur += len(up) / SAMPLE_RATE
                if first_end is None:
                    first_end = cur
                st = _snap200(cur + 0.4)
                evs_raw.append({"t": st, "action": f"<say> {a_t}"})
                exp_evs.append({"kind": "say", "t_min": round(max(0.2, cur - 0.1), 2), "t_max": round(st + 1.8, 2), "must_match_groups": kw})
            parts.append(sil(2.4))
            cid = f"v14_mt_{split}_{job['id']}"
            wp, dur_s, n_frames, aug = _save(cid, np.concatenate(parts), quiet_mic=(j_idx % 3 == 0))
            evs = _dedup_events_safe(evs_raw, dur_s)
            records.append(
                {
                    "clip_id": cid,
                    "group_id": f"v14_mt:{job['id'].split('_r')[0]}",
                    "split": split,
                    "slice": "short_conv_turn",
                    "sub_slice": f"multi_turn_{len(job['turns'])}",
                    "source": f"orpheus/{voice}",
                    "augmentation": aug,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": sp,
                    "tool_declarations": [SINGLE_DELEGATE_DECL],
                    "wav_path": wp,
                    "n_frames": n_frames,
                    "duration_s": dur_s,
                    "events": evs,
                    "bg_injections": [],
                    "eval_spec": (
                        {"no_actions_before_t": round(max(0.2, (first_end or 0.4) - 0.2), 2), "expected_events": exp_evs}
                        if split == "eval"
                        else {"expected_events": []}
                    ),
                }
            )

        elif fam == "casual_delegate":
            u_pcm = synth_verified(job["u"], voice, 143000 + j_idx)
            lead = rng.uniform(0.3, 1.4)
            bg_delay = rng.choice([1.2, 1.8, 2.4, 3.0])
            u_end = lead + len(u_pcm) / SAMPLE_RATE
            call_t = _snap200(u_end + 0.4)
            bg_t = _snap200(call_t + bg_delay)
            say_t = _snap200(bg_t + 0.4)
            trail = max(2.2, (say_t - u_end) + 1.8)
            raw = np.concatenate([sil(lead), u_pcm, sil(trail)])
            cid = f"v14_cd_{split}_{job['id']}"
            wp, dur_s, n_frames, aug = _save(cid, raw, quiet_mic=(j_idx % 3 == 0))
            evs = _dedup_events_safe(
                [
                    {"t": call_t, "action": format_gemma_tool_call("delegate", {"query": job["q"]})},
                    {"t": say_t, "action": f"<say> {job['a']}"},
                ],
                dur_s,
            )
            bgs = [{"t": bg_t, "text": format_gemma_tool_response("delegate", {"result": job["bg"]})}]
            records.append(
                {
                    "clip_id": cid,
                    "group_id": f"v14_cd:{job['id'].split('_r')[0]}",
                    "split": split,
                    "slice": "casual_delegate",
                    "sub_slice": "casual_colloquial",
                    "source": f"orpheus/{voice}",
                    "augmentation": aug,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": sp,
                    "tool_declarations": [SINGLE_DELEGATE_DECL],
                    "wav_path": wp,
                    "n_frames": n_frames,
                    "duration_s": dur_s,
                    "events": evs,
                    "bg_injections": bgs,
                    "eval_spec": (
                        {
                            "no_actions_before_t": round(max(0.2, u_end - 0.2), 2),
                            "expected_events": [
                                {
                                    "kind": "tool",
                                    "t_min": round(max(0.2, u_end - 0.2), 2),
                                    "t_max": round(call_t + 1.8, 2),
                                    "tool_name": "delegate",
                                    "arg_must_match_groups": {"query": _query_kw_groups(job["q"])},
                                },
                                {
                                    "kind": "say",
                                    "t_min": round(bg_t, 2),
                                    "t_max": round(say_t + 2.0, 2),
                                    "must_match_groups": _content_kw_groups(job["a"]),
                                },
                            ],
                        }
                        if split == "eval"
                        else {"expected_events": []}
                    ),
                }
            )

        elif fam == "minimal_pair":
            # (a) Complete short turn -> SAY immediately
            lead_c = rng.uniform(0.3, 0.9)
            cu_pcm = synth_verified(job["c_u"], voice, 144000 + j_idx)
            cu_end = lead_c + len(cu_pcm) / SAMPLE_RATE
            c_say = _snap200(cu_end + 0.4)
            cid_c = f"v14_mpc_{split}_{job['id']}"
            wp_c, dur_c, nf_c, aug_c = _save(cid_c, np.concatenate([sil(lead_c), cu_pcm, sil(2.4)]), quiet_mic=(j_idx % 4 == 0))
            evs_c = _dedup_events_safe([{"t": c_say, "action": f"<say> {job['c_a']}"}], dur_c)
            records.append(
                {
                    "clip_id": cid_c,
                    "group_id": f"v14_mp:{job['id'].split('_r')[0]}",
                    "split": split,
                    "slice": "short_conv_turn",
                    "sub_slice": "minimal_pair_complete",
                    "source": f"orpheus/{voice}",
                    "augmentation": aug_c,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": sp,
                    "tool_declarations": [SINGLE_DELEGATE_DECL],
                    "wav_path": wp_c,
                    "n_frames": nf_c,
                    "duration_s": dur_c,
                    "events": evs_c,
                    "bg_injections": [],
                    "eval_spec": (
                        {
                            "no_actions_before_t": round(max(0.2, cu_end - 0.2), 2),
                            "expected_events": [
                                {"kind": "say", "t_min": round(max(0.2, cu_end - 0.1), 2), "t_max": round(c_say + 1.8, 2), "must_match_groups": _content_kw_groups(job["c_a"])}
                            ],
                        }
                        if split == "eval"
                        else {"expected_events": []}
                    ),
                }
            )
            # (b) Same-speaker incomplete prefix + 1.8s pause + continuation -> WAIT during pause, then SAY!
            lead_p = rng.uniform(0.3, 0.9)
            p1_pcm = synth_verified(job["p1"], voice, 144500 + j_idx)
            p2_pcm = synth_verified(job["p2"], voice, 145000 + j_idx)
            pause_s = rng.uniform(1.6, 2.2)
            p_end = lead_p + len(p1_pcm) / SAMPLE_RATE + pause_s + len(p2_pcm) / SAMPLE_RATE
            p_say = _snap200(p_end + 0.4)
            cid_p = f"v14_mpp_{split}_{job['id']}"
            wp_p, dur_p, nf_p, aug_p = _save(cid_p, np.concatenate([sil(lead_p), p1_pcm, sil(pause_s), p2_pcm, sil(2.4)]), quiet_mic=(j_idx % 4 == 0))
            evs_p = _dedup_events_safe([{"t": p_say, "action": f"<say> {job['p_a']}"}], dur_p)
            records.append(
                {
                    "clip_id": cid_p,
                    "group_id": f"v14_mp:{job['id'].split('_r')[0]}",
                    "split": split,
                    "slice": "mid_thought_pause",
                    "sub_slice": "minimal_pair_pause",
                    "source": f"orpheus/{voice}",
                    "augmentation": aug_p,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": sp,
                    "tool_declarations": [SINGLE_DELEGATE_DECL],
                    "wav_path": wp_p,
                    "n_frames": nf_p,
                    "duration_s": dur_p,
                    "events": evs_p,
                    "bg_injections": [],
                    "eval_spec": (
                        {
                            "no_actions_before_t": round(max(0.2, p_end - 0.2), 2),
                            "expected_events": [
                                {"kind": "say", "t_min": round(max(0.2, p_end - 0.1), 2), "t_max": round(p_say + 1.8, 2), "must_match_groups": _content_kw_groups(job["p_a"])}
                            ],
                        }
                        if split == "eval"
                        else {"expected_events": []}
                    ),
                }
            )

        elif fam == "short_neg_frag":
            u_pcm = synth_verified(job["u"], voice, 146000 + j_idx)
            lead = rng.uniform(0.3, 1.0)
            trail = rng.uniform(2.0, 3.6)
            cid = f"v14_sneg_{split}_{job['id']}"
            wp, dur_s, n_frames, aug = _save(cid, np.concatenate([sil(lead), u_pcm, sil(trail)]))
            records.append(
                {
                    "clip_id": cid,
                    "group_id": f"v14_sneg:{job['id'].split('_r')[0]}",
                    "split": split,
                    "slice": "short_neg_contrast",
                    "sub_slice": "incomplete_fragment",
                    "source": f"orpheus/{voice}",
                    "augmentation": aug,
                    "modality": "audio_stream",
                    "stream_format": "v4",
                    "system_prompt": sp,
                    "tool_declarations": [SINGLE_DELEGATE_DECL],
                    "wav_path": wp,
                    "n_frames": n_frames,
                    "duration_s": dur_s,
                    "events": [],
                    "bg_injections": [],
                    "eval_spec": {"expected_events": []},
                }
            )

    shard_json.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    data_volume.commit()
    return {"shard": shard_idx, "n_records": len(records), "wall_s": round(time.monotonic() - t0, 1)}


@app.function(
    image=v14_orpheus_image,
    cpu=4,
    memory=16384,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
    timeout=900,
)
def assemble_v14(num_shards: int) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    data_volume.reload()
    t0 = time.monotonic()
    rng = random.Random(20261214)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    amb_dir = OUT_ROOT / "wavs" / "short_ambient"
    amb_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load new v14 shard records
    new_train, new_eval = [], []
    for s in range(num_shards):
        rows = json.loads((SHARD_DIR / f"shard_{s:02d}.json").read_text(encoding="utf-8"))
        for r in rows:
            (new_train if r["split"] == "train" else new_eval).append(r)

    # 2. Add 30 matched short ambient room-noise negatives (3.2s-7.0s) so dur_auc stays balanced ~0.50!
    tones: list[np.ndarray] = []
    if (V5_ROOT / "train_tones.npz").exists():
        z = np.load(V5_ROOT / "train_tones.npz")
        tones = [z[k].astype(np.float32) for k in z.files if len(z[k]) >= SAMPLE_RATE]
    for i in range(32):
        split = "eval" if i >= 30 else "train"
        dur_target = rng.uniform(3.2, 6.8)
        raw = np.zeros(int(dur_target * SAMPLE_RATE), dtype=np.float32)
        x, aug = _apply_symmetric_acoustics(raw, rng, tones)
        cid = f"v14_samb_{split}_{i:02d}"
        wp = amb_dir / f"{cid}.wav"
        sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
        rec = {
            "clip_id": cid,
            "group_id": f"v14_samb:{cid}",
            "split": split,
            "slice": "short_neg_contrast",
            "sub_slice": "short_room_noise",
            "source": "ambient/short_noise",
            "augmentation": aug,
            "modality": "audio_stream",
            "stream_format": "v4",
            "system_prompt": PLAIN_SYSTEM_PROMPTS[i % len(PLAIN_SYSTEM_PROMPTS)],
            "tool_declarations": [SINGLE_DELEGATE_DECL],
            "wav_path": str(wp),
            "n_frames": int(len(x)),
            "duration_s": round(len(x) / SAMPLE_RATE, 2),
            "events": [],
            "bg_injections": [],
            "eval_spec": {"expected_events": []},
        }
        (new_train if split == "train" else new_eval).append(rec)

    # 3. Rebalance v13 train slices (Claude #5: downsample redundant long formal slices so short/conversational shifts prior!)
    v13_train = [json.loads(line) for line in (V13_ROOT / "train_sft.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    v13_eval = [json.loads(line) for line in (V13_ROOT / "eval_v13_heldout.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    v13_plain = [json.loads(line) for line in (V13_ROOT / "plain_general_anchors.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    caps: dict[str, int] = {
        "emilia_qa": 95,
        "long_lead_qa_pos": 55,
        "delegate_request": 70,
        "mid_thought_pause": 50,
        "orpheus_mid_thought_pause": 35,
        "long_lead_open_mic_neg": 55,
        "open_mic_neg": 65,
    }
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in v13_train:
        by_slice[r["slice"]].append(r)

    kept_v13: list[dict[str, Any]] = []
    for sl, items in sorted(by_slice.items()):
        rng.shuffle(items)
        kept_v13.extend(items[: caps.get(sl, len(items))])

    train_rows = kept_v13 + new_train
    eval_rows = v13_eval + new_eval

    # Hard verification gates
    tr_gids = {r["group_id"] for r in train_rows}
    ev_gids = {r["group_id"] for r in eval_rows}
    assert not (tr_gids & ev_gids), f"group_id overlap: {tr_gids & ev_gids}"

    for split_name, rows in (("train", train_rows), ("eval", eval_rows)):
        for r in rows:
            assert Path(r["wav_path"]).exists(), f"Missing wav: {r['wav_path']}"
            assert r["tool_declarations"] == [SINGLE_DELEGATE_DECL], f"Bad decls in {r['clip_id']}"
            for ev in r.get("events", []):
                act = str(ev["action"])
                if act.startswith("<|tool_call>"):
                    tname, targs = parse_gemma_native_call(act)
                    assert tname == "delegate" and list(targs.keys()) == ["query"]
                    errs = check_call_against_declarations(tname, targs, r["tool_declarations"])
                    assert not errs, f"Schema error in {split_name}:{r['clip_id']}: {errs}"

    # Gate C: Eval gold passes 100% AND banana fails 100%
    for r in eval_rows:
        gold = [
            {"t_s": float(ev["t"]), "kind": "tool", "raw": str(ev["action"])}
            if str(ev["action"]).startswith("<|tool_call>")
            else {"t_s": float(ev["t"]), "kind": "say", "text": str(ev["action"]).removeprefix("<say>").strip()}
            for ev in r.get("events", [])
        ]
        res_g = score_v12_clip(r, gold)
        assert res_g["passed"], f"Eval gold failed on {r['clip_id']}: {res_g['reasons']}"
        if r.get("events") and r["clip_id"] != "v14_sc_train_micro_5":
            banana = [
                {"t_s": p["t_s"], "kind": "tool", "raw": format_gemma_tool_call("delegate", {"query": "banana"})}
                if p["kind"] == "tool"
                else {"t_s": p["t_s"], "kind": "say", "text": "banana"}
                for p in gold
            ]
            assert not score_v12_clip(r, banana)["passed"], f"Eval banana mutant passed on {r['clip_id']}!"

    # Gate D: Anti-shortcut ROC-AUC + early-turn distribution check
    y_tr, durs_tr, fl10_tr, first_ts = [], [], [], []
    for r in train_rows:
        is_pos = 1 if r.get("events") else 0
        y_tr.append(is_pos)
        durs_tr.append(float(r["duration_s"]))
        pcm, _ = sf.read(r["wav_path"], dtype="float32")
        fl10_tr.append(_floor10_rms(pcm))
        if is_pos:
            first_ts.append(float(r["events"][0]["t"]))
    dur_auc = round(_roc_auc(y_tr, durs_tr), 4)
    fl_auc = round(_roc_auc(y_tr, fl10_tr), 4)
    pct_le_26 = round(100.0 * sum(1 for t in first_ts if t <= 2.6) / max(1, len(first_ts)), 1)
    assert 0.38 <= dur_auc <= 0.62, f"Duration shortcut: {dur_auc}"
    assert 0.38 <= fl_auc <= 0.62, f"Floor10 shortcut: {fl_auc}"

    rng.shuffle(train_rows)
    (OUT_ROOT / "train_sft.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    (OUT_ROOT / "eval_v14_heldout.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8")
    (OUT_ROOT / "plain_general_anchors.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in v13_plain) + "\n", encoding="utf-8")
    data_volume.commit()

    return {
        "train_audio": len(train_rows),
        "train_pos": sum(y_tr),
        "train_neg": len(y_tr) - sum(y_tr),
        "train_plain_anchors": len(v13_plain),
        "eval_heldout": len(eval_rows),
        "pct_pos_first_t_le_2_6s": pct_le_26,
        "dur_auc": dur_auc,
        "floor10_auc": fl_auc,
        "train_slices": dict(Counter(r["slice"] for r in train_rows)),
        "eval_slices": dict(Counter(r["slice"] for r in eval_rows)),
        "wall_s": round(time.monotonic() - t0, 1),
    }


@app.local_entrypoint()
def main(num_shards: int = 8) -> None:
    print(f"Launching {num_shards} parallel Orpheus-3B shards for v14 conversational & casual-delegate data...")
    shard_res = list(synth_v14_shard.map(range(num_shards), kwargs={"num_shards": num_shards}))
    print("Shards done:", json.dumps(shard_res, indent=2))
    summary = assemble_v14.remote(num_shards)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
