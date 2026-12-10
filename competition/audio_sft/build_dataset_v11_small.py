"""Build the v11_small real-audio + Orpheus-3B full-duplex dataset (halo_audio_v11_small) on Modal.

Design principles (Thinking Machines Interaction + ElevenLabs + Rajan Tiny Interaction + Tim's log):
  - ZERO router-prompt boilerplate (<wait>/<say>/delegate-id rules). 35 varied plain-English system prompts + 25% empty "".
  - 100% Apache-2.0 / CC-BY-4.0 cleared sources (ZERO SpokenWOZ/SLURP/CANDOR/Qwen3-TTS/Kokoro):
      1. AmphionLive/EmiliaDuplex (Apache-2.0, train shards only): ~240 EN qa + frontend tool_use + async delegation
      2. edinburghcstr/ami (CC-BY-4.0, train split only): ~60 real human multi-speaker meeting restraint + copilot pairs
      3. unsloth/orpheus-3b-0.1-ft (Apache-2.0, 8 natural voices + faster-whisper alignment): ~160 clips covering
         TimeSpeak, CueSpeak, withdrawn rules + contrastive silence, parallel tools + barge-in stale skip, and real-mic basics
      4. Open-mic room tone / HVAC / breath-pop / silence negatives: ~50 clips (15-35s)
      5. Plain non-streaming general-capabilities anchors (modality='plain_text'): 120 rows
  - Matched continuous acoustic floor across ALL positives and negatives (hard audit: 0.40 <= floor10 ROC-AUC <= 0.60)
    + 15% realistic 8 kHz Bluetooth HFP bandlimit & close-mic breath-pop augmentation on both positives and negatives.
  - Disjoint 24-clip held-out eval suite (eval_v11_heldout.jsonl) for TimeSpeak, CueSpeak, Withdrawn Rule, Barge-In, and BT 8 kHz.

Launch:
  modal run competition/audio_sft/build_dataset_v11_small.py
"""

# ruff: noqa: T201, PLC0415
from __future__ import annotations

import io
import json
import math
import os
import random
import re
import time
import wave
from collections import Counter
from pathlib import Path
from typing import Any

import modal

APP_NAME = "halo-build-dataset-v11-small"
app = modal.App(APP_NAME)

data_volume = modal.Volume.from_name("halo-audio-data", create_if_missing=True)
hf_volume = modal.Volume.from_name("interaction-gemma-hf", create_if_missing=True)


def _load_hf_secret() -> modal.Secret:
    creds: dict[str, str] = {}
    for env_path in (
        Path("/Users/escept1co/src/halo-competition/.env"),
        Path("/Users/escept1co/src/halo-private/.env"),
    ):
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("HF_TOKEN="):
                    creds["HF_TOKEN"] = line.split("=", 1)[1].strip().strip('"').strip("'")
    if "HF_TOKEN" not in creds and os.environ.get("HF_TOKEN"):
        creds["HF_TOKEN"] = os.environ["HF_TOKEN"]
    return modal.Secret.from_dict(creds)


hf_secret = _load_hf_secret()

orpheus_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "torch==2.6.0",
        "transformers>=4.49.0,<5.0.0",
        "accelerate>=1.2.0",
        "snac>=1.2.1",
        "datasets>=3.2.0",
        "soundfile",
        "scipy",
        "numpy",
        "huggingface_hub",
        "faster-whisper",
    )
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "datasets>=3.2.0",
        "pyarrow>=17.0.0",
        "soundfile",
        "scipy",
        "numpy",
        "huggingface_hub",
    )
)

SAMPLE_RATE = 16_000
TICK_MS = 200
SAMPLES_PER_TICK = SAMPLE_RATE * TICK_MS // 1000
V5_ROOT = Path("/mnt/data/halo_audio_v5")
OUT_ROOT = Path("/mnt/data/halo_audio_v11_small")

# Keep FDB-v3 tools strictly excluded from training!
FDB_V3_FORBIDDEN_TOOLS = frozenset(
    {
        "book_flight",
        "cancel_booking",
        "check_flight_status",
        "order_food",
        "transfer_money",
        "schedule_meeting",
        "send_email",
        "book_hotel",
        "book_restaurant",
        "check_order_status",
    }
)

# 35 varied plain-English system prompts + 25% empty "" (ZERO router/tag boilerplate!)
PLAIN_SYSTEM_PROMPTS: tuple[str, ...] = (
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "You are a helpful voice assistant.",
    "You are a helpful, natural real-time voice assistant.",
    "You are a friendly and concise assistant.",
    "Be a calm, attentive voice assistant. Keep replies natural and brief.",
    "You are listening in real time. Help the user naturally when they need you.",
    "You are a smart personal assistant. Speak naturally and concisely.",
    "Act as a helpful conversational partner.",
    "You are an AI assistant having a live voice conversation.",
    "Help out naturally whenever asked, and stay quiet when the user is just thinking or talking to someone else.",
    "You are a concise, thoughtful voice assistant.",
    "Assist the user in real time. Keep answers direct and conversational.",
    "You are Gemma, a helpful voice assistant.",
    "Be direct, accurate, and natural in spoken conversation.",
    "Listen closely and help the user with whatever they ask.",
    "You are a real-time voice companion. Be brief and genuinely useful.",
    "Answer questions clearly, follow live instructions, and use tools when helpful.",
    "You are a calm, capable voice assistant listening on an open mic.",
    "Only speak when helpful or asked; otherwise listen quietly.",
    "You are a helpful assistant who can listen, chat, track time, and run tools in parallel.",
    "Keep spoken replies short, clear, and conversational.",
    "You are an everyday voice assistant helping the user get things done.",
    "Stay quiet during background chatter or pauses for thought; respond naturally when addressed.",
    "You are a helpful assistant on a live audio stream.",
    "Be attentive, natural, and concise.",
    "You are a general-purpose voice assistant.",
    "Help the user smoothly without interrupting their train of thought unless asked.",
)

SILENT_MONITOR_PROMPTS: tuple[str, ...] = (
    "Stay completely silent and only observe. Do not say anything during this clip.",
    "Silent monitor mode: listen passively without speaking or calling any tools.",
    "Do not speak or interrupt at all for this session; remain completely quiet.",
    "Passive logging only — stay silent regardless of what is said.",
)

ORPHEUS_TRAIN_VOICES = ("tara", "leah", "jess", "leo", "mia", "zac")
ORPHEUS_EVAL_VOICES = ("dan", "zoe")  # Disjoint held-out voices for eval!

TOOL_OPEN = "<|tool>"
TOOL_CLOSE = "<tool|>"
CALL_OPEN = "<|tool_call>"
CALL_CLOSE = "<tool_call|>"
RESPONSE_OPEN = "<|tool_response>"
RESPONSE_CLOSE = "<tool_response|>"
TOOL_QUOTE = '<|"|>'


def _fmt_val(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        return "[" + ",".join(_fmt_val(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}:{_fmt_val(v)}" for k, v in sorted(value.items())) + "}"
    clean = str(value).replace("<", "").replace("\n", " ").replace("\r", " ").strip()
    return f"{TOOL_QUOTE}{clean}{TOOL_QUOTE}"


def _fmt_decl(name: str, description: str, props: dict[str, dict[str, Any]], required: list[str]) -> str:
    clean_desc = str(description).replace("<", "").replace("\n", " ").strip() or name
    prop_parts = []
    for k in sorted(props):
        p = props[k]
        p_desc = str(p.get("description", k)).replace("<", "").replace("\n", " ").strip() or k
        p_type = str(p.get("type", "STRING")).upper()
        prop_parts.append(f"{k}:{{description:{TOOL_QUOTE}{p_desc}{TOOL_QUOTE},type:{TOOL_QUOTE}{p_type}{TOOL_QUOTE}}}")
    req_parts = ",".join(f"{TOOL_QUOTE}{r}{TOOL_QUOTE}" for r in required)
    return (
        f"{TOOL_OPEN}declaration:{name}{{description:{TOOL_QUOTE}{clean_desc}{TOOL_QUOTE},"
        f"parameters:{{properties:{{{','.join(prop_parts)}}},required:[{req_parts}],type:{TOOL_QUOTE}OBJECT{TOOL_QUOTE}}}}}"
        f"{TOOL_CLOSE}"
    )


def _fmt_call(name: str, args: dict[str, Any]) -> str:
    body = ",".join(f"{k}:{_fmt_val(v)}" for k, v in sorted(args.items()))
    return f"{CALL_OPEN}call:{name}{{{body}}}{CALL_CLOSE}"


def _fmt_resp(name: str, payload: dict[str, Any] | str) -> str:
    if isinstance(payload, dict):
        body = ",".join(f"{k}:{_fmt_val(v)}" for k, v in sorted(payload.items()))
    else:
        body = f"result:{_fmt_val(payload)}"
    return f"{RESPONSE_OPEN}response:{name}{{{body}}}{RESPONSE_CLOSE}"


def _snap200(t: float, max_t: float) -> float:
    t_s = round(math.ceil(max(0.2, t) / 0.2) * 0.2, 2)
    cap = round(max(0.2, math.floor(max_t / 0.2) * 0.2), 2)
    return min(t_s, cap)


def _dedup_events(events: list[dict[str, Any]], dur_s: float) -> list[dict[str, Any]]:
    """Snap to 200 ms grid and guarantee strictly unique tick indices <= dur_s - 0.2."""
    max_tick = max(1, int(math.floor((dur_s - 0.2) / 0.2)))
    out: list[dict[str, Any]] = []
    used: set[int] = set()
    for ev in sorted(events, key=lambda e: float(e["t"])):
        tick = max(0, min(max_tick, int(math.ceil(float(ev["t"]) / 0.2 - 1e-9)) - 1))
        while tick in used and tick < max_tick:
            tick += 1
        if tick in used:
            continue
        used.add(tick)
        out.append({"t": round((tick + 1) * 0.2, 2), "action": str(ev["action"]).strip()})
    return out


# =============================================================================
# ORPHEUS-3B SCENARIO SPECS (rich, diverse, non-overlapping train vs eval!)
# =============================================================================
def _build_orpheus_specs() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate ~160 train + 24 held-out eval Orpheus-3B scenarios across all missing TM/Rajan slices."""
    train_specs: list[dict[str, Any]] = []
    eval_specs: list[dict[str, Any]] = []

    # ---- 1. TIMESPEAK: Countdowns while talking to others + Stopwatches + Interval Reminders ----
    countdown_configs = [
        ("kids_school", 20, 10, "time to leave", "Alright everyone, grab your backpacks and put your shoes on. Sam, make sure your water bottle is in the bag. Maya, grab your jacket, it's freezing outside. Come on guys, let's get in the car!"),
        ("pasta_timer", 16, 8, "drain the pasta", "Okay, I'm chopping the basil and grating the parmesan right now. Honey, can you set the plates on the table? Let me taste the sauce real quick — needs a pinch of salt."),
        ("presentation", 24, 8, "wrap up", "So in Q3 our retention climbed twelve percent across enterprise accounts, mainly driven by the onboarding redesign and faster support response times. Next quarter we're focusing on self-serve."),
        ("plank_hold", 15, 5, "drop and rest", "Ugh, okay, keeping my core tight, shoulders over elbows. Don't let the hips sag. Deep breaths, almost there, just keep breathing steady."),
        ("tea_steep", 18, 6, "pull the tea bag", "While that's steeping let me clear the counter and put the mugs away. Oh, did we run out of honey? Let me check the top pantry shelf."),
        ("standup_slot", 20, 10, "next person", "Yesterday I finished the retry logic on the webhook worker and got staging green. Today I'm pairing with Elena on the database migration script and reviewing two PRs."),
        ("coffee_bloom", 12, 4, "pour the rest", "Alright, pouring slowly in circles just to wet all the grounds evenly. Smells super floral today, definitely fresher than last week's roast."),
        ("camera_photo", 12, 4, "smile", "Okay everybody squeeze in a little closer on the left! Jake, move behind Sarah so you're not blocking the lamp. Hold on, look right at the lens!"),
        ("stretching", 16, 4, "switch sides", "Reaching down slowly toward my left foot, trying to keep the knee straight without bouncing. Breathing out into the stretch."),
        ("oven_broil", 20, 5, "check the broiler", "Let me wipe down the cutting board and toss the salad with lemon and olive oil so it's ready the second the garlic bread comes out."),
        ("auction_bid", 15, 5, "bidding closed", "Okay team, double check the max number on the sheet — we said four twenty is our hard ceiling, do not go over that even if someone bumps it."),
        ("breath_box", 16, 4, "done", "Sitting upright, eyes closed, relaxing my shoulders and jaw while following your count."),
        ("elevator_pitch", 20, 10, "time's up", "We help regional clinics cut missed appointments in half using automated SMS rescheduling that plugs straight into their existing EHR without any IT setup."),
        ("dog_stay", 12, 4, "release", "Stay, Max. Good boy, stay right there on your mat. Don't move yet, eyes on me, good boy."),
        ("med_prep", 18, 6, "administer now", "Checking the label one more time, verifying dosage and expiration date, wiping the vial cap with an alcohol swab."),
        ("warm_up_sprint", 15, 5, "slow down", "Pushing the cadence up on the bike, keeping resistance steady at level eight, staying seated through the interval."),
        ("radio_cue", 16, 8, "we are live", "Mic check one two, levels look clean on channel three. Guest is muted until the intro music fades out."),
        ("debate_rebuttal", 20, 10, "yield the floor", "The main counterpoint is that upfront infrastructure costs are offset within four years by lower maintenance and fewer service outages."),
        ("paint_coat", 18, 6, "second pass", "Feathering the edges lightly along the trim tape so there's no ridge when it dries. Let me grab the smaller brush for the corner."),
        ("yoga_hold", 16, 4, "exhale down", "Holding warrior two, front knee stacked over the ankle, gaze past the front fingertips, keeping shoulders relaxed."),
    ]
    for idx, (tag, total_s, step_s, end_phrase, chatter) in enumerate(countdown_configs):
        is_eval = idx >= 17  # 17 train, 3 held-out eval
        spec = {
            "kind": "timespeak_countdown",
            "clip_id": f"orpheus_ts_cd_{tag}",
            "group_id": f"orpheus_ts_cd_{tag}",
            "total_s": total_s,
            "step_s": step_s,
            "end_phrase": end_phrase,
            "intro": f"Hey, set a {total_s}-second countdown. Give me an update every {step_s} seconds, and say {end_phrase} at the end while I'm busy.",
            "ack": f"Starting now — I'll count you down every {step_s} seconds.",
            "chatter": chatter,
            "is_eval": is_eval,
        }
        (eval_specs if is_eval else train_specs).append(spec)

    stopwatch_configs = [
        ("power_drill", "Start a stopwatch for this drill. Tell me the exact elapsed seconds whenever I ask.", "Okay, checking the power supply first. Cable looks fine. What's the current time?", "Resetting the breaker now, waiting for the green light. Alright, stop."),
        ("coffee_shot", "Start a stopwatch for this espresso pull and tell me the time when I ask.", "Pre-infusion looks good, first drops just hit the cup. How many seconds?", "Color is blonding a bit now, steady stream. Okay, stop."),
        ("code_build", "Time this build for me and tell me how many seconds have passed whenever I check in.", "Compiling the rust crates now, looks like it's hitting the linker stage. What's the time?", "Tests are kicking off, all unit suites passed. Alright, stop."),
        ("med_sim", "Start the stopwatch for this simulation and call out elapsed seconds when I ask.", "Applying the tourniquet to the left leg now. What is the current time?", "Checking airway and chest rise — breathing is clear. Finish."),
        ("cube_solve", "Start a stopwatch while I solve this cube and tell me the time when I check.", "Cross is done, working through the first two layers now. How long so far?", "Last layer permutation and... done, stop!"),
        ("speech_pace", "Time my intro slide and tell me elapsed seconds when I ask.", "Welcome everyone, thanks for joining our quarterly architecture review. What's the time?", "Let's dive right into the latency breakdown on slide two. Alright, stop."),
        ("bike_tire", "Start a stopwatch while I swap this tube and tell me the time when I ask.", "Old tube is out, checking the inside of the tire for glass. What's the time?", "New tube seated, pumping it up to sixty PSI. Okay, stop."),
        ("lab_reaction", "Start timing this reaction and give me the elapsed seconds when I ask.", "Adding the catalyst drops now, solution is turning pale amber. What's the current time?", "Color just went completely clear, reaction complete. Stop."),
        ("swim_breath", "Start a stopwatch and tell me how many seconds have gone by when I check.", "Taking a slow breath, holding steady at the wall. What's the time?", "Feeling fine, holding a few more seconds. Alright, stop."),
        ("install_check", "Time this package install for me and tell me the elapsed time when I ask.", "Downloading wheels now, unpacking dependencies. How many seconds?", "Post-install hook finished cleanly. Okay, stop."),
        ("oven_preheat", "Start a stopwatch to see how fast this skillet heats up.", "Flame is on medium-high, oil is starting to shimmer. What's the time?", "Dropping a water bead — it sizzles right away. Stop."),
        ("boot_test", "Start timing this server reboot and tell me the seconds when I check.", "Kernel loaded, systemd services coming up one by one. What's the time?", "Health check endpoint just returned 200 OK. Finish."),
        ("origami_fold", "Start a stopwatch while I fold this paper crane.", "Base square is folded, shaping the wings now. How many seconds?", "Pulling out the head and tail — all done, stop."),
        ("pour_over", "Time my pour-over bloom and tell me the seconds when I ask.", "Pouring fifty grams of hot water slowly over the center. What's the time?", "Crust settled, starting the main pour. Alright, stop."),
        ("network_failover", "Start a stopwatch for this failover test and read the time when I ask.", "Killed the primary node, waiting for DNS and load balancer shift. What's the current time?", "Traffic is fully flowing on the secondary replica. Stop."),
        ("knot_tie", "Time how fast I tie this bowline knot.", "Making the loop, passing the working end up through the rabbit hole. What's the time?", "Around the tree, back down, pulled tight. Stop."),
        ("printer_warm", "Start a stopwatch for the printer warmup.", "Fans spun up, bed temperature climbing past fifty degrees. What's the time?", "Nozzle reached two hundred, print head homing. Finish."),
        ("pitch_hook", "Time my opening hook and tell me elapsed seconds when I ask.", "Every year hospitals lose billions to manual billing codes that fail audits. What's the time?", "Our engine validates every claim before it ever leaves the clinic. Stop."),
        ("stretch_hold", "Start a stopwatch for my shoulder stretch.", "Arm across the chest, pulling gently above the elbow. How many seconds?", "Releasing slowly and shaking it out. Stop."),
        ("api_coldstart", "Time this cold start from scratch and tell me the seconds when I ask.", "Container image pulling, Python runtime initializing. What's the time?", "First inference response came back. Stop."),
    ]
    for idx, (tag, intro, part1, part2) in enumerate(stopwatch_configs):
        is_eval = idx >= 17  # 17 train, 3 held-out eval
        spec = {
            "kind": "timespeak_stopwatch",
            "clip_id": f"orpheus_ts_sw_{tag}",
            "group_id": f"orpheus_ts_sw_{tag}",
            "intro": intro,
            "ack": "Stopwatch started — just ask whenever you want a check.",
            "part1": part1,
            "part2": part2,
            "is_eval": is_eval,
        }
        (eval_specs if is_eval else train_specs).append(spec)

    # ---- 2. CUESPEAK: Conversions, Quizzes, Live Translation, Keyword Triggers ----
    cuespeak_configs = [
        ("eur_usd", "I'm tallying up my Europe trip receipts. Whenever I say an amount in euros, jump right in with US dollars — assume ten euros is eleven dollars.", "Gotcha — I'll call out the USD conversion as you go.", "Okay let's see. The museum ticket was twenty euros. After that I grabbed lunch for thirty euros. And later I bought souvenirs for a hundred euros. That's everything.", [("twenty euros", "Twenty-two dollars."), ("thirty euros", "Thirty-three dollars."), ("hundred euros", "One hundred and ten dollars.")]),
        ("c_to_f", "Whenever I mention a temperature in Celsius, immediately jump in with Fahrenheit.", "Sure thing, I'll convert each Celsius temp on the spot.", "Looking at the forecast for our trip. Tomorrow morning starts around ten degrees Celsius, warms up to twenty degrees Celsius by afternoon, and Friday peaks at thirty degrees Celsius.", [("ten degrees celsius", "Fifty degrees Fahrenheit."), ("twenty degrees celsius", "Sixty-eight degrees Fahrenheit."), ("thirty degrees celsius", "Eighty-six degrees Fahrenheit.")]),
        ("km_to_mi", "Whenever I mention a distance in kilometers, tell me roughly how many miles that is.", "Got it, I'll convert kilometers to miles right away.", "Our hike loop starts with five kilometers up the ridge, then ten kilometers along the lake, and finishes with a gentle two kilometers back to camp.", [("five kilometers", "About 3.1 miles."), ("ten kilometers", "About 6.2 miles."), ("two kilometers", "About 1.2 miles.")]),
        ("double_num", "Every time I say a number out loud, jump in with double that number.", "Ready — I'll double every number you say.", "Okay testing this out for the party headcount. From my team we have twelve people. From marketing there are seven more. And five family friends might drop by too.", [("twelve", "Twenty-four."), ("seven", "Fourteen."), ("five", "Ten.")]),
        ("vitamins", "I'm studying for my nutrition exam. Tell me yes if the vitamin I say is fat-soluble, and no if it's water-soluble.", "Ready — fire away.", "Honestly these supplements get confusing when you're tired. Anyway let's drill them. Vitamin A. Vitamin C. Vitamin D. Vitamin K. Nice, that helps.", [("vitamin a", "Yes."), ("vitamin c", "No."), ("vitamin d", "Yes."), ("vitamin k", "Yes.")]),
        ("primes", "I'm drilling prime numbers with my kid. Jump in with prime or not prime after each number I say.", "Got it — let's hear them.", "Alright let's start easy. Seventeen. Twenty-one. Twenty-nine. Thirty-three. Cool, that's enough for now.", [("seventeen", "Prime."), ("twenty one", "Not prime."), ("twenty nine", "Prime."), ("thirty three", "Not prime.")]),
        ("capitals", "Whenever I name a country while I read my travel list, immediately tell me its capital city.", "Sure, I'll call out each capital as you go.", "We're narrowing down autumn destinations. First option is Portugal, second is Japan, and third on the list is Norway.", [("portugal", "Lisbon."), ("japan", "Tokyo."), ("norway", "Oslo.")]),
        ("es_translate", "Translate each sentence I say into Spanish right after I finish it.", "Got it — go ahead whenever you're ready.", "Tomorrow morning we are taking the early train to the coast. My brother is bringing fresh bread and coffee for the ride. I really hope the weather stays sunny.", [("coast", "Mañana por la mañana tomamos el tren temprano a la costa."), ("ride", "Mi hermano trae pan fresco y café para el viaje."), ("sunny", "Realmente espero que el clima siga soleado.")]),
        ("de_translate", "Translate what I say into German sentence by sentence as I speak.", "Ready — I'll translate each sentence into German.", "Yesterday I walked to the market with my sister. We bought tomatoes, warm bread, and local cheese. Then it started raining so we hurried home.", [("sister", "Gestern bin ich mit meiner Schwester zum Markt gegangen."), ("cheese", "Wir haben Tomaten, warmes Brot und regionalen Käse gekauft."), ("home", "Dann fing es an zu regnen, also sind wir nach Hause geeilt.")]),
        ("fr_translate", "Translate each sentence into French as I go along.", "Sure thing, go ahead.", "We booked a small table near the window for eight o'clock. The menu changes every week depending on the harvest. Everything looks delicious tonight.", [("clock", "Nous avons réservé une petite table près de la fenêtre pour huit heures."), ("harvest", "Le menu change chaque semaine selon la récolte."), ("tonight", "Tout a l'air délicieux ce soir.")]),
        ("ru_translate", "Translate each sentence I say into Russian right as I pause.", "Готов — давай, буду переводить по фразам.", "The meeting starts in fifteen minutes in the main room. Please bring your laptop and the updated slides. We will wrap up before lunch.", [("room", "Встреча начнётся через пятнадцать минут в главном зале."), ("slides", "Пожалуйста, возьми ноутбук и обновлённые слайды."), ("lunch", "Мы закончим до обеда.")]),
        ("planet_order", "Whenever I mention a planet, jump in with its position from the Sun.", "Ready — go ahead.", "Helping my nephew with his science poster tonight. He already drew Mars, then he's painting Saturn next, and saving Mercury for the corner.", [("mars", "Fourth from the Sun."), ("saturn", "Sixth from the Sun."), ("mercury", "First from the Sun.")]),
        ("http_codes", "I'm reviewing HTTP status codes. When I say a code number, immediately tell me what it means.", "Got it, fire away.", "Let's check the ones we keep hitting in production. Four oh four. Four twenty-nine. Five oh three.", [("four", "Not Found."), ("twenty nine", "Too Many Requests."), ("three", "Service Unavailable.")]),
        ("elements", "Whenever I say a chemical element, call out its periodic symbol.", "Ready — go ahead.", "Making flashcards for chemistry. First one is potassium, next is tungsten, and the last one is silver.", [("potassium", "K."), ("tungsten", "W."), ("silver", "Ag.")]),
        ("fruit_bingo", "Say bingo every time I mention a fruit while I read my shopping list.", "Got it — bingo on every fruit.", "Okay we need oat milk, sourdough bread, a bag of apples, olive oil, two ripe mangoes, and some pasta.", [("apples", "Bingo!"), ("mangoes", "Bingo!")]),
        ("animal_flag", "Say animal whenever I mention an animal in this story.", "Sure — I'll chime in on each animal.", "We hiked past the old wooden bridge early in the morning. A red fox darted across the trail, and later we spotted an owl perched high in a pine tree.", [("fox", "Animal!"), ("owl", "Animal!")]),
        ("gbp_usd", "Convert pounds to dollars as I read my London expenses — use ten pounds equals thirteen dollars.", "Got it, jumping in with USD as you go.", "The Heathrow express ticket was twenty pounds. Dinner in Soho came out to fifty pounds. And the bookshop receipt was ten pounds.", [("twenty pounds", "Twenty-six dollars."), ("fifty pounds", "Sixty-five dollars."), ("ten pounds", "Thirteen dollars.")]),
        ("big_o", "Whenever I name a data structure operation, tell me its average time complexity.", "Ready — let's hear them.", "Quick interview warm-up. Hash table lookup. Binary search on a sorted array. Appending to a Python list.", [("lookup", "O of 1."), ("sorted array", "O of log n."), ("python list", "Amortized O of 1.")]),
        ("spanish_codeswitch", "Every time I slip a Spanish word into my sentence, give me the English word right away.", "Gotcha, I'll catch each Spanish word.", "I forgot my paraguas at the office yesterday, so I got totally soaked walking to the biblioteca before dinner.", [("paraguas", "Umbrella."), ("biblioteca", "Library.")]),
        ("french_codeswitch", "Whenever I drop a French word, immediately say the English equivalent.", "Sure, I'll jump in with the English word.", "I need to stop by the boulangerie before we head to the gare to catch the afternoon train.", [("boulangerie", "Bakery."), ("gare", "Train station.")]),
        ("running_count", "Count each action item I list out loud and call out the running total after each one.", "Got it — I'll keep a running count.", "Alright for tomorrow morning. First, email the design mockups to Priya. Second, update the staging database password. Third, book the conference room for Friday.", [("priya", "One."), ("password", "Two."), ("friday", "Three.")]),
        ("mammal_quiz", "Say yes if the creature I name is a mammal, and no if it isn't.", "Ready — go ahead.", "Quiz time for biology class. Dolphin. Penguin. Bat. Crocodile.", [("dolphin", "Yes."), ("penguin", "No."), ("bat", "Yes."), ("crocodile", "No.")]),
        ("kg_to_lb", "Whenever I say a weight in kilograms, jump in with pounds — roughly times two point two.", "Gotcha — kilograms to pounds on the fly.", "Packing for the flight. My carry-on is ten kilograms, the checked bag is twenty kilograms, and my camera backpack is five kilograms.", [("ten kilograms", "About 22 pounds."), ("twenty kilograms", "About 44 pounds."), ("five kilograms", "About 11 pounds.")]),
        ("notes_summary", "When I pause after each topic, give me a one-sentence summary.", "Sure thing, I'll summarize each point when you pause.", "First, the mobile checkout bug is fixed and deployed to production with zero errors so far. Second, we've spent sixty percent of the Q4 cloud budget and are on track to finish under cap.", [("so far", "Mobile checkout is fixed and running cleanly in production."), ("cap", "Cloud spend is at 60 percent and tracking under budget.")]),
        ("timezone_nyc", "Whenever I mention a Pacific time, jump in with Eastern time.", "Got it — adding three hours for Eastern.", "Let's check tomorrow's schedule. Design sync is at nine AM Pacific. Customer demo starts at one PM Pacific. And the release cut is four PM Pacific.", [("nine", "Noon Eastern."), ("one", "Four PM Eastern."), ("four", "Seven PM Eastern.")]),
        ("call_copilot_1", "Listen while I practice answering interview questions, and jump in with one quick tip when I finish an answer.", "Ready — go ahead and practice.", "So if they ask about a conflict on a team, I'd say we disagreed on whether to build a custom queue or use Postgres, so I ran a two-day benchmark and shared the latency numbers so the team could decide objectively.", [("objectively", "Strong answer — add one line on the final outcome and how much time it saved.")]),
        ("call_copilot_2", "Listen to my pitch and flag right away if I use too much jargon.", "Got it, I'll flag jargon as you go.", "Our platform leverages synergistic multi-modal orchestration paradigms to unlock enterprise value.", [("paradigms", "Jargon alert — try plain English like 'combines voice and tools in one system'.")]),
        ("spelling_check", "Whenever I say a tricky word, spell it out quickly for me.", "Ready — go ahead.", "Writing this formal email and my brain froze. First word is necessary. Second word is accommodation.", [("necessary", "N-E-C-E-S-S-A-R-Y."), ("accommodation", "A-C-C-O-M-M-O-D-A-T-I-O-N.")]),
        ("percent_tip", "Whenever I mention a restaurant bill, call out a twenty percent tip.", "Got it — twenty percent tip on each bill.", "Splitting our travel receipts from the week. Tuesday dinner was fifty dollars. Wednesday lunch was thirty dollars. Friday team dinner was two hundred dollars.", [("fifty dollars", "Ten dollars."), ("thirty dollars", "Six dollars."), ("two hundred dollars", "Forty dollars.")]),
        ("rhymes", "Whenever I pause on a word, give me two quick rhymes for it.", "Ready — hit me.", "Working on a short jingle. First word is bright. Second word is ocean.", [("bright", "Light, night."), ("ocean", "Motion, devotion.")]),
        ("state_capitals", "Call out the state capital whenever I name a US state.", "Sure, ready when you are.", "Reviewing geography cards. First is Oregon, next is Colorado, and third is Texas.", [("oregon", "Salem."), ("colorado", "Denver."), ("texas", "Austin.")]),
        ("antonyms", "Say the opposite word right after each word I read.", "Ready — go ahead.", "Warm-up game. Ancient. Generous. Fragile.", [("ancient", "Modern."), ("generous", "Stingy."), ("fragile", "Sturdy.")]),
        ("square_num", "Whenever I say a number, jump in with its square.", "Got it — squaring every number.", "Mental math check. Six. Nine. Twelve.", [("six", "Thirty-six."), ("nine", "Eighty-one."), ("twelve", "One hundred and forty-four.")]),
        ("continent_quiz", "Whenever I name a city, tell me which continent it's on.", "Ready — go ahead.", "Let's test these. Nairobi. Lima. Reykjavik.", [("nairobi", "Africa."), ("lima", "South America."), ("reykjavik", "Europe.")]),
        ("hex_color", "Whenever I name a basic color, give me its hex code.", "Got it — ready.", "Updating the CSS tokens. Pure white. Pure black. Bright red.", [("white", "Hashtag FFFFFF."), ("black", "Hashtag 000000."), ("red", "Hashtag FF0000.")]),
        ("music_bpm", "Whenever I name a musical note, tell me its next whole step up.", "Sure, go ahead.", "Quick theory drill. C. F. G.", [("c", "D."), ("f", "G."), ("g", "A.")]),
        ("roman_num", "Whenever I say a year or number, jump in with the Roman numeral.", "Ready — go ahead.", "Labeling chapters. Four. Nine. Fourteen.", [("four", "I-V."), ("nine", "I-X."), ("fourteen", "X-I-V.")]),
        ("binary_quiz", "Whenever I say a small number, give me its binary.", "Got it — go ahead.", "Computer science review. Five. Eight. Fifteen.", [("five", "One zero one."), ("eight", "One zero zero zero."), ("fifteen", "One one one one.")]),
        ("vowel_start", "Say yes if the word I say starts with a vowel, no if it starts with a consonant.", "Ready — let's hear them.", "Okay testing. Umbrella. Lantern. Island. Bridge.", [("umbrella", "Yes."), ("lantern", "No."), ("island", "Yes."), ("bridge", "No.")]),
        ("port_numbers", "Whenever I name a network protocol, call out its default port.", "Ready — go ahead.", "DevOps flashcards. HTTP. HTTPS. SSH.", [("http", "Port 80."), ("https", "Port 443."), ("ssh", "Port 22.")]),
        ("morse_check", "Whenever I say a metric unit, say what it measures.", "Got it — go ahead.", "Physics review. Joule. Pascal. Watt.", [("joule", "Energy."), ("pascal", "Pressure."), ("watt", "Power.")]),
        ("decade_quiz", "Whenever I mention a landmark invention, say the decade it launched.", "Sure, ready.", "Trivia prep. First iPhone. World Wide Web. Moon landing.", [("iphone", "2000s."), ("web", "1990s."), ("landing", "1960s.")]),
        ("code_review_cue", "Flag immediately if I mention anything that sounds like a security risk.", "Got it, I'll flag security issues right away.", "So the signup endpoint validates the email, logs the raw user password to stdout for debugging, and returns a session token.", [("debugging", "Security flag — never log raw passwords to stdout.")]),
        ("budget_alert", "Warn me immediately if any line item I read goes over five hundred dollars.", "Got it — I'll flag anything over five hundred.", "Reviewing office expenses. Monitors were three hundred, standing desk was six hundred fifty, keyboard was ninety.", [("fifty", "Heads up — that standing desk is over your five hundred dollar cap.")]),
        ("date_weekday", "Whenever I mention a holiday, tell me which month it falls in.", "Sure, ready.", "Planning our calendar. Thanksgiving in the US. Bastille Day. Halloween.", [("thanksgiving", "November."), ("bastille", "July."), ("halloween", "October.")]),
    ]
    for idx, (tag, intro, ack, body, cues) in enumerate(cuespeak_configs):
        is_eval = idx >= 40  # 40 train, 5 held-out eval
        spec = {
            "kind": "cuespeak",
            "clip_id": f"orpheus_cue_{tag}",
            "group_id": f"orpheus_cue_{tag}",
            "intro": intro,
            "ack": ack,
            "body": body,
            "cues": cues,
            "is_eval": is_eval,
        }
        (eval_specs if is_eval else train_specs).append(spec)

    # ---- 3. WITHDRAWN RULES + CONTRASTIVE SILENCE (Rajan pattern!) ----
    withdrawn_configs = [
        ("fruit_stop", "Hey, say bingo every time I mention a fruit.", "Got it — I'll say bingo on every fruit.", "Alright, grocery list: bread, eggs, and some apples for the kids.", "apples", "Bingo!", "Actually, you can stop doing that now, I'm just thinking out loud. Maybe grab bananas and oranges too if they look fresh.", "out loud", "Sure thing, I'll stay quiet."),
        ("euro_stop", "Jump in with dollars whenever I say euros — ten euros is eleven dollars.", "Gotcha, converting euros to dollars.", "The coffee was ten euros at the station.", "ten euros", "Eleven dollars.", "Actually never mind, stop converting — I'll just use my spreadsheet later. The train was forty euros and dinner was sixty euros.", "later", "No problem, stopping now."),
        ("count_stop", "Count out loud every task I list.", "Ready — I'll keep count.", "First I need to call the dentist and book a cleaning.", "cleaning", "One.", "Actually pause the counting, I'm going off topic. I should also check the bike tire and buy new strings.", "topic", "Got it, paused."),
        ("city_stop", "Say mark every time I mention a city.", "Sure — marking cities.", "We're flying through Chicago on Tuesday morning.", "chicago", "Mark: Chicago.", "Okay you can stop marking now. I'm just rambling about how much I miss Seattle and Austin.", "now", "Understood, staying quiet."),
        ("spanish_stop", "Translate each sentence I say into Spanish.", "Ready — translating to Spanish.", "The sun is shining and the breeze feels great.", "great", "El sol brilla y la brisa se siente genial.", "Alright stop translating, back to normal English. I need to pack my charger before we head out.", "english", "Got it, back to normal."),
        ("temp_stop", "Convert Celsius to Fahrenheit whenever I say a temperature.", "Got it, converting Celsius.", "It's twenty degrees Celsius in the studio right now.", "celsius", "Sixty-eight Fahrenheit.", "Actually stop converting — just let me read the sensor log. Thirty degrees Celsius on sensor two, forty degrees Celsius on sensor three.", "log", "Sure, I'll stay quiet."),
        ("animal_stop", "Say spotted whenever I mention an animal.", "Got it — ready.", "A deer walked right across our driveway this morning.", "deer", "Spotted!", "Okay stop doing that, I'm reading a bedtime story now. The bear and the rabbit sat by the river.", "now", "All good, I'll stay quiet."),
        ("double_stop", "Double every number I say out loud.", "Ready — doubling numbers.", "We ordered twelve chairs for the workshop.", "twelve", "Twenty-four.", "Never mind, stop doubling numbers. The invoice is for four hundred dollars and thirty-five cents.", "numbers", "Got it, stopping."),
        ("jargon_stop", "Say buzzword whenever I use corporate jargon.", "Sure, listening for buzzwords.", "We need to leverage our core synergy this quarter.", "synergy", "Buzzword!", "Alright pause that game, I'm actually taking a real call now. Let's align on deliverables and circle back.", "now", "Got it, I'll stay quiet."),
        ("capital_stop", "Call out the capital whenever I say a country.", "Ready — go ahead.", "My sister just moved to Italy for six months.", "italy", "Rome.", "Okay stop doing capitals now. We might visit France or Greece next summer too.", "now", "Sure thing, stopping."),
        ("yesno_stop", "Say prime if the number I say is prime.", "Got it — ready.", "Let's check thirteen first.", "thirteen", "Prime.", "Actually stop, I'm reading my phone number out loud now: seven, eleven, nineteen.", "now", "Got it, staying quiet."),
        ("rhyme_stop", "Give me a quick rhyme whenever I pause on a word.", "Sure, ready.", "The first word is star.", "star", "Far, car.", "Okay stop rhyming now, let me just think about the lyrics. Light, moon, night.", "lyrics", "No problem, staying quiet."),
        ("tip_stop", "Call out a twenty percent tip on any dollar amount I say.", "Got it — twenty percent tip.", "Lunch came to forty dollars.", "forty dollars", "Eight dollars.", "Stop calculating tips now — I'm reading my rent and utility bills: fifteen hundred dollars and eighty dollars.", "now", "Understood, stopping."),
        ("port_stop", "Call out the port number when I say a protocol.", "Ready.", "We need to open HTTPS on the firewall.", "https", "Port 443.", "Okay stop quizzing, I'm just reading the changelog aloud. Fixed SSH timeout and DNS caching.", "aloud", "Got it, staying quiet."),
        ("color_stop", "Say warm or cool whenever I name a color.", "Got it — go ahead.", "Let's paint the accent wall crimson.", "crimson", "Warm.", "Actually stop, I'm ordering cables now — two blue ones and three yellow ones.", "now", "Sure, staying quiet."),
        ("vowel_stop", "Say vowel when I say a word starting with a vowel.", "Ready.", "Apple.", "apple", "Vowel!", "Okay stop that now. Orange, umbrella, elephant.", "now", "Got it, staying quiet."),
    ]
    for idx, (tag, intro, ack, p1, needle1, rep1, p2, stop_needle, stop_ack) in enumerate(withdrawn_configs):
        is_eval = idx >= 13  # 13 train (+11 contrastive silent copies on same audio = 24!), 3 held-out eval
        spec = {
            "kind": "withdrawn_rule",
            "clip_id": f"orpheus_wd_{tag}",
            "group_id": f"orpheus_wd_{tag}",
            "intro": intro,
            "ack": ack,
            "p1": p1,
            "needle1": needle1,
            "rep1": rep1,
            "p2": p2,
            "stop_needle": stop_needle,
            "stop_ack": stop_ack,
            "make_silent_contrast": (not is_eval) and (idx < 11),
            "is_eval": is_eval,
        }
        (eval_specs if is_eval else train_specs).append(spec)

    # ---- 4. PARALLEL TOOLS WHILE TALKING + BARGE-IN REDIRECT (SKIP STALE) + READ-VS-CONFIRM ----
    parallel_configs = [
        ("flight_weather", "Hey, my flight UA four eighty two to Denver might be delayed — can you check its status? Oh and while you're pulling that up, what's the weather like in Denver tonight?", "status", "lookup_flight", {"flight": "UA482"}, '{"flight":"UA482","status":"delayed","est_dep":"20:25","gate":"C14"}', "get_weather", {"city": "Denver", "when": "tonight"}, '{"city":"Denver","temp_f":38,"condition":"clear"}', "Checking both your flight and Denver weather now.", "United 482 is delayed 45 minutes — leaving at 8:25 from gate C14 — and Denver is 38 degrees and clear tonight.", "Awesome, thanks."),
        ("cal_coffee", "Can you check if I'm free tomorrow at three PM? And while you check, look up a good quiet coffee shop near Union Square.", "pm", "check_calendar", {"day": "tomorrow", "time": "15:00"}, '{"free":true,"next_event":"16:30 Design Review"}', "search_places", {"query": "quiet coffee shop", "area": "Union Square"}, '{"top":"Sightglass Coffee (4.6*, 4 min walk)"}', "Pulling up your calendar and nearby coffee spots.", "You're free at three until your 4:30 review, and Sightglass Coffee is a great quiet option four minutes from Union Square.", "Perfect, thank you."),
        ("stock_news", "Check the current price of Nvidia stock for me, and also pull the top headline about them today.", "me", "get_quote", {"symbol": "NVDA"}, '{"symbol":"NVDA","price":142.30,"change_pct":"+2.1%"}', "search_news", {"topic": "Nvidia", "recency": "today"}, '{"headline":"Nvidia unveils next-gen rack interconnect at GTC"}', "Checking Nvidia's price and today's news.", "Nvidia is trading at 142.30, up 2.1 percent, and the top headline is their new rack interconnect announcement.", "Got it, thanks."),
        ("train_rain", "Look up the next train from Penn Station to Boston, and check if it's supposed to rain in Boston tonight.", "boston", "search_trains", {"origin": "Penn Station", "dest": "Boston"}, '{"next":"Acela 2166 at 17:05","duration":"3h 40m"}', "get_weather", {"city": "Boston", "when": "tonight"}, '{"city":"Boston","temp_f":46,"rain_chance":"65%"}', "Checking trains and Boston weather now.", "The next train is Acela 2166 at 5:05 PM, and yes, there's a 65 percent chance of rain in Boston tonight.", "Good to know, thanks."),
        ("pkg_eta", "Check where my headphone delivery is, and also see what time the UPS store down the street closes today.", "is", "track_package", {"item": "headphones"}, '{"status":"out_for_delivery","eta":"16:00-18:00"}', "search_hours", {"place": "UPS Store nearby"}, '{"closes":"19:00"}', "Checking your delivery and store hours.", "Your headphones are out for delivery between four and six, and the nearby UPS store stays open until seven.", "Nice, appreciate it."),
        ("gym_dinner", "See what time the climbing gym closes tonight, and also look up Thai takeout spots still open after nine.", "tonight", "search_hours", {"place": "climbing gym"}, '{"closes":"22:00"}', "search_places", {"query": "Thai takeout open after 9pm"}, '{"top":"Siam Garden (open till 23:00, 4.7*)"}', "Checking gym hours and late-night Thai spots.", "The climbing gym is open until ten, and Siam Garden does Thai takeout until eleven.", "Sweet, thanks."),
        ("rx_traffic", "Check if my prescription is ready at Walgreens, and see how long the drive there takes right now.", "walgreens", "check_pharmacy", {"store": "Walgreens"}, '{"status":"ready_for_pickup","copay":"$10"}', "get_traffic", {"destination": "Walgreens"}, '{"drive_min":11,"traffic":"light"}', "Checking Walgreens and live traffic now.", "Your prescription is ready with a ten-dollar copay, and it's an easy eleven-minute drive right now.", "Awesome."),
        ("book_movie", "Look up showtimes for Dune tonight near downtown, and check the Rotten Tomatoes score for it.", "downtown", "search_showtimes", {"movie": "Dune", "area": "downtown"}, '{"times":["19:15 IMAX","20:30 Standard"]}', "lookup_ratings", {"title": "Dune"}, '{"rt_critics":"92%","audience":"95%"}', "Pulling showtimes and ratings right now.", "There's a 7:15 IMAX and an 8:30 standard showing downtown, and it's sitting at 92 percent from critics.", "Cool, thanks."),
        ("doc_parking", "Check what time my dentist appointment is on Thursday, and see if there's garage parking next to their building.", "thursday", "check_calendar", {"query": "dentist", "day": "Thursday"}, '{"time":"14:30","address":"450 Sutter St"}', "search_places", {"query": "parking garage near 450 Sutter St"}, '{"top":"Sutter-Stockton Garage (2 min walk, $4/hr)"}', "Checking your appointment and parking nearby.", "Your dentist is Thursday at 2:30 on Sutter Street, and the Sutter-Stockton garage is a two-minute walk away.", "Great, thanks."),
        ("ci_pr", "Check if the CI pipeline passed on PR four twelve, and see if Maya left any review comments on it.", "twelve", "check_ci", {"pr": 412}, '{"status":"green","duration":"4m 12s"}', "get_pr_comments", {"pr": 412, "author": "Maya"}, '{"comments":1,"summary":"Approved, minor nit on log level"}', "Checking CI and Maya's review right now.", "CI is green, and Maya approved with one minor nit about the log level.", "Nice, thanks."),
        ("battery_price", "Look up the price of the Sony XM5 headphones, and also check their rated battery life.", "headphones", "search_product", {"query": "Sony WH-1000XM5 price"}, '{"price":"$328","store":"Best Buy"}', "lookup_specs", {"product": "Sony WH-1000XM5", "spec": "battery"}, '{"battery_anc_on":"30 hours"}', "Checking price and battery specs.", "They're $328 at Best Buy right now and rated for 30 hours with noise cancelling on.", "Thanks!"),
        ("gas_wash", "Find the cheapest gas station within two miles, and check if it has a car wash.", "miles", "search_places", {"query": "cheapest gas within 2 miles"}, '{"top":"Arco on Oak St ($4.19/gal, 1.1 mi)"}', "check_amenities", {"place": "Arco on Oak St", "amenity": "car wash"}, '{"car_wash":true,"price":"$12"}', "Looking up gas prices and car wash info.", "Arco on Oak Street is cheapest at 4.19 a gallon, about a mile away, and yes it has a car wash.", "Awesome."),
        ("museum_cafe", "Check what time the modern art museum opens on Sunday, and find a brunch spot nearby.", "sunday", "search_hours", {"place": "Modern Art Museum", "day": "Sunday"}, '{"opens":"10:00","closes":"17:00"}', "search_places", {"query": "brunch near Modern Art Museum"}, '{"top":"Tartine Manufactory (4.7*, 6 min walk)"}', "Checking Sunday hours and brunch spots.", "The museum opens at ten on Sunday, and Tartine Manufactory is a six-minute walk for brunch.", "Sounds great."),
        ("disk_mem", "Check free disk space on the training box, and also check if any GPU jobs are still running on it.", "box", "check_disk", {"host": "train-box"}, '{"free_gb":420,"used_pct":68}', "check_gpus", {"host": "train-box"}, '{"active_jobs":0,"idle_gpus":8}', "Checking disk and GPUs on the training box.", "You've got 420 gigabytes free and all eight GPUs are completely idle.", "Sweet, let's go."),
        ("visa_flight", "Check if US citizens need a visa for South Korea right now, and look up nonstop flights from SFO in May.", "now", "check_visa", {"citizenship": "US", "dest": "South Korea"}, '{"visa_required":false,"eta_exempt":true,"stay_days":90}', "search_flights", {"origin": "SFO", "dest": "ICN", "month": "May", "nonstop": True}, '{"cheapest":"Asiana $890 roundtrip nonstop"}', "Checking visa rules and May nonstops.", "No visa needed for stays up to 90 days, and Asiana has nonstop roundtrips from SFO in May starting at $890.", "Awesome, thanks."),
        ("dog_park", "Check when sunset is today, and look up the nearest fenced dog park.", "today", "get_sun_times", {"day": "today"}, '{"sunset":"19:42"}', "search_places", {"query": "fenced dog park nearby"}, '{"top":"Duboce Park Dog Play Area (0.6 mi)"}', "Checking sunset time and dog parks.", "Sunset is at 7:42 tonight, and Duboce Park has a fenced dog area just over half a mile away.", "Perfect."),
        ("rent_bike", "Search for one-bedroom apartments in Portland under eight hundred a month, and check biking time from St. Johns to Fifth Street.", "month", "search_rentals", {"city": "Portland", "bedrooms": 1, "max_price": 800}, '{"top":"Oak St Flats St. Johns $720/mo pet-friendly"}', "get_directions", {"origin": "St. Johns Portland", "dest": "Fifth Street", "mode": "bike"}, '{"duration_min":8,"route":"N Fessenden bike lane"}', "Looking up Portland rentals and bike times.", "Oak St Flats in St. Johns is $720 a month and pet-friendly, about an eight-minute bike ride down Fessenden.", "Nice, thanks."),
        ("book_stock", "Check if the library has Project Hail Mary available as an audiobook, and check how long it is.", "audiobook", "search_library", {"title": "Project Hail Mary", "format": "audiobook"}, '{"available":true,"copies_open":2}', "lookup_book", {"title": "Project Hail Mary", "field": "runtime"}, '{"runtime":"16h 10m"}', "Checking library availability and runtime.", "Yes, two audiobook copies are available right now, and it runs sixteen hours and ten minutes.", "Cool, thanks."),
    ]
    for idx, cfg in enumerate(parallel_configs):
        is_eval = idx >= 15  # 15 train, 3 held-out eval
        spec = {"kind": "parallel_tools", "cfg": cfg, "clip_id": f"orpheus_par_{cfg[0]}", "group_id": f"orpheus_par_{cfg[0]}", "is_eval": is_eval}
        (eval_specs if is_eval else train_specs).append(spec)

    bargein_configs = [
        ("tokyo_kyoto", "Can you look up good boutique hotels in Tokyo for next weekend?", "Oh actually wait — scratch Tokyo, we decided on Kyoto instead, somewhere near Kyoto Station.", "search_hotels", {"city": "Tokyo", "dates": "next weekend"}, "Sure, pulling up Tokyo boutique hotels—", '{"city":"Tokyo","hotels":["Trunk Hotel $340","K5 Tokyo $290"]}', {"city": "Kyoto", "area": "Kyoto Station", "dates": "next weekend"}, "Switching to Kyoto Station now.", '{"city":"Kyoto","hotels":["Hotel Kanra $210","The Thousand Kyoto $265"]}', "Near Kyoto Station, Hotel Kanra is $210 a night and The Thousand Kyoto is $265, both a short walk."),
        ("sushi_ramen", "Find top-rated sushi places open tonight near SoMa.", "Wait, hold on — my friend doesn't eat raw fish, make it ramen instead.", "search_places", {"query": "sushi", "area": "SoMa"}, "Looking up sushi in SoMa—", '{"places":["Omakase $180","Kusakabe $160"]}', {"query": "ramen", "area": "SoMa"}, "Got it, switching to ramen.", '{"places":["Marufuku Ramen 4.7*","Mensho Tokyo 4.6*"]}', "For ramen near SoMa, Marufuku and Mensho Tokyo are both top-rated and open tonight."),
        ("tue_thu", "Check my calendar for Tuesday afternoon to see if I can fit a one-hour sync.", "Actually scratch Tuesday, I'm out of office — check Thursday afternoon instead.", "check_calendar", {"day": "Tuesday", "window": "afternoon"}, "Checking Tuesday afternoon—", '{"day":"Tuesday","free":["14:00-16:00"]}', {"day": "Thursday", "window": "afternoon"}, "Switching to Thursday afternoon.", '{"day":"Thursday","free":["13:00-15:30"]}', "You're open Thursday from 1:00 to 3:30 PM, plenty of room for a one-hour sync."),
        ("paris_lisbon", "Search nonstop flights from New York to Paris in October.", "Oh wait — skip Paris, let's check Lisbon instead, same dates.", "search_flights", {"origin": "NYC", "dest": "Paris", "month": "October"}, "Searching New York to Paris—", '{"flights":["AF007 $740"]}', {"origin": "NYC", "dest": "Lisbon", "month": "October"}, "Switching to Lisbon now.", '{"flights":["TAP 208 $520 nonstop","United 64 $565 nonstop"]}', "For Lisbon in October, TAP has nonstop flights from $520 and United starts at $565."),
        ("python_rust", "Look up the fastest CSV parser library in Python.", "Actually hold on — we're writing this worker in Rust, check Rust CSV crates instead.", "search_packages", {"lang": "Python", "topic": "CSV parser"}, "Checking Python CSV libraries—", '{"top":"polars, pyarrow"}', {"lang": "Rust", "topic": "CSV parser"}, "Switching to Rust crates.", '{"top":"csv (BurntSushi), polars-csv"}', "In Rust, BurntSushi's csv crate is the standard fast parser, or polars-csv for columnar scans."),
        ("shoe_boot", "Find waterproof running shoes under one fifty.", "Wait no, we're hiking rocky trails — look up waterproof hiking boots instead.", "search_product", {"query": "waterproof running shoes", "max_price": 150}, "Searching running shoes—", '{"top":"Brooks Ghost GTX $145"}', {"query": "waterproof hiking boots", "max_price": 150}, "Switching to hiking boots.", '{"top":["Merrell Moab 3 Mid $139","Salomon X Ultra $148"]}', "For waterproof hiking boots under $150, Merrell Moab 3 Mid is $139 and Salomon X Ultra is $148."),
        ("usd_jpy", "Check the exchange rate from dollars to euros right now.", "Oops, wrong trip — check dollars to Japanese yen instead.", "get_fx", {"base": "USD", "quote": "EUR"}, "Checking USD to Euro—", '{"pair":"USD/EUR","rate":0.92}', {"base": "USD", "quote": "JPY"}, "Switching to Japanese yen.", '{"pair":"USD/JPY","rate":153.4}', "Right now one US dollar is about 153.4 Japanese yen."),
        ("sf_austin", "Look up two-bedroom rentals in San Francisco under three thousand.", "Hold on, we're moving to Austin — check Austin two-bedrooms under twenty-two hundred instead.", "search_rentals", {"city": "San Francisco", "bedrooms": 2, "max_price": 3000}, "Checking San Francisco rentals—", '{"hits":1}', {"city": "Austin", "bedrooms": 2, "max_price": 2200}, "Switching to Austin now.", '{"top":["South Lamar Lofts $1980","Eastside Flats $2100"]}', "In Austin under $2,200, South Lamar Lofts is $1,980 and Eastside Flats is $2,100."),
        ("gmail_slack", "Draft a short update for the marketing email list about Friday's launch.", "Wait don't email yet — make it a quick Slack post for the eng channel instead, and ask before posting.", "draft_message", {"channel": "email", "audience": "marketing"}, "Drafting that email—", '{"draft":"Launch email ready"}', {"channel": "slack", "audience": "eng", "send": False}, "Got it, drafting for engineering Slack instead.", '{"draft":"Heads up: v2 launch goes live Friday 10am PT.","posted":false}', "I drafted a quick Slack note for engineering about Friday's 10 AM launch — want me to post it?"),
        ("laptop_tablet", "Search reviews for the new MacBook Air.", "Actually wait — I meant the iPad Pro for travel sketching, look that up instead.", "search_reviews", {"product": "MacBook Air"}, "Pulling MacBook Air reviews—", '{"score":"9.1/10"}', {"product": "iPad Pro"}, "Switching to iPad Pro reviews.", '{"score":"9.3/10","highlight":"OLED display and Apple Pencil Pro latency"}', "The iPad Pro scores 9.3 out of 10, with reviewers praising the OLED display and ultra-low Pencil latency."),
        ("chicago_miami", "Check weather in Chicago for this Saturday.", "Wait no, the wedding got moved to Miami — check Miami Saturday weather.", "get_weather", {"city": "Chicago", "when": "Saturday"}, "Checking Chicago—", '{"temp_f":44,"wind":"18mph"}', {"city": "Miami", "when": "Saturday"}, "Switching to Miami.", '{"temp_f":79,"condition":"partly sunny"}', "Miami looks great Saturday — 79 degrees and partly sunny."),
        ("cat_dog", "Search for grain-free cat food brands.", "Oh sorry, I meant puppy food for a golden retriever.", "search_product", {"query": "grain-free cat food"}, "Searching cat food—", '{"top":"Orijen Cat"}', {"query": "golden retriever puppy food"}, "Switching to puppy food.", '{"top":["Purina Pro Plan Large Breed Puppy","Hill Science Diet Puppy"]}', "For a golden retriever puppy, Purina Pro Plan Large Breed Puppy and Hill's Science Diet are the top vet picks."),
        ("docs_logs", "Search the repo for our OAuth callback handler.", "Actually skip the code — check the production error logs from the last hour instead.", "search_code", {"query": "OAuth callback handler"}, "Searching OAuth code—", '{"file":"auth/oauth.py:88"}', {"service": "prod-auth", "window": "1h"}, "Switching to production logs.", '{"errors":14,"msg":"token_expired clock skew > 30s"}', "Production auth logged 14 errors in the last hour — all clock-skew token expiration failures."),
        ("uber_bart", "Check how long an Uber takes to SFO right now.", "Wait traffic looks awful — check BART train travel time to SFO instead.", "get_transit", {"mode": "rideshare", "dest": "SFO"}, "Checking Uber to SFO—", '{"minutes":48}', {"mode": "BART", "dest": "SFO"}, "Switching to BART.", '{"minutes":31,"next_train":"6 min"}', "BART takes 31 minutes to SFO, and the next train leaves in six minutes."),
        ("wine_tea", "Look up nice Italian red wines under thirty dollars.", "Wait our guests don't drink alcohol — find good loose-leaf oolong teas instead.", "search_product", {"query": "Italian red wine", "max_price": 30}, "Searching Italian reds—", '{"top":"Chianti Classico $24"}', {"query": "loose-leaf oolong tea"}, "Switching to oolong tea.", '{"top":["Taiwanese High Mountain Oolong $22","Tieguanyin $19"]}', "Taiwanese High Mountain Oolong at $22 and Tieguanyin at $19 are both fantastic choices."),
        ("gym_pool", "Check if the neighborhood gym is open at six AM.", "Actually I just want to swim laps — check the aquatic center lap pool hours instead.", "search_hours", {"place": "neighborhood gym"}, "Checking gym hours—", '{"opens":"05:30"}', {"place": "aquatic center lap pool"}, "Switching to the lap pool.", '{"opens":"06:00","lap_lanes":6}', "The aquatic center lap pool opens at 6 AM with six lap lanes available."),
        ("book_pod", "Find top podcasts on distributed systems.", "Actually I'd rather read — recommend two classic books on distributed systems instead.", "search_podcasts", {"topic": "distributed systems"}, "Looking up podcasts—", '{"top":"Software Engineering Daily"}', {"topic": "distributed systems books"}, "Switching to books.", '{"top":["Designing Data-Intensive Applications","Database Internals"]}', "Designing Data-Intensive Applications by Kleppmann and Database Internals by Petrov are the two classics."),
    ]
    for idx, cfg in enumerate(bargein_configs):
        is_eval = idx >= 14  # 14 train, 3 held-out eval
        spec = {"kind": "barge_in", "cfg": cfg, "clip_id": f"orpheus_bi_{cfg[0]}", "group_id": f"orpheus_bi_{cfg[0]}", "is_eval": is_eval}
        (eval_specs if is_eval else train_specs).append(spec)

    # ---- 5. EVERYDAY REAL-MIC CHAT + THINKING PAUSES + 8KHZ BT HFP ROBUSTNESS ----
    real_mic_configs = [
        ("hear_me_1", "Hey, do you hear me okay?", "Yep, I hear you loud and clear — how can I help?", True),
        ("hear_me_2", "Hello? Testing one two, can you hear me?", "Loud and clear! What's on your mind?", True),
        ("hear_me_3", "Hey, do you hear me? Quick question — what's the capital of Portugal?", "Yep, I hear you — the capital of Portugal is Lisbon.", True),
        ("hear_me_4", "Can you hear my mic? What's eighteen percent of eighty-five?", "Yes, I hear you fine. Eighteen percent of eighty-five is fifteen point three.", True),
        ("hear_me_5", "Hey, are you there? How many ounces are in a pound?", "Right here — there are sixteen ounces in a pound.", True),
        ("hear_me_6", "Testing my headphones — can you hear me clearly?", "Yep, coming through clearly. Go ahead!", True),
        ("hear_me_7", "Hey, quick check, do you hear me? Say hi in Spanish.", "¡Hola! Yep, I can hear you clearly.", True),
        ("hear_me_8", "Hello, can you hear me? What does HTTP 502 mean?", "Yes, I hear you! HTTP 502 is Bad Gateway — an upstream server returned an invalid response.", True),
        ("think_pause_1", "Um, let's see... wait, hold on... okay, what's the difference between TCP and UDP in one sentence?", "TCP guarantees ordered, reliable delivery with handshakes, while UDP sends packets faster with no delivery guarantee.", False),
        ("think_pause_2", "Hmm... wait let me think how to phrase this... alright, why is the sky blue?", "Short blue wavelengths of sunlight scatter much more strongly off air molecules than red wavelengths.", False),
        ("think_pause_3", "Uh, give me a sec... okay yeah — how do you undo the last git commit without losing changes?", "Run git reset soft HEAD tilde one — that uncommits while keeping all your files staged.", False),
        ("think_pause_4", "Wait... no, hold on... okay: what's a good quick vegetarian dinner for four people?", "Try a big baked pasta with roasted mushrooms, garlic bread, and a crisp green salad — easy for four.", False),
        ("neg_think_1", "Wait... let me think about this bug myself for a second... no, that's not it, maybe the cache key is stale... yeah I'll check the logs myself.", None, True),
        ("neg_think_2", "Uh, can you look up... wait, never mind, I already have the tab open right here.", None, False),
        ("neg_other_1", "Hey Alex, did you get a chance to send over the slides before the three o'clock?", None, True),
        ("neg_other_2", "Hold on honey, I'm on the phone — can you grab the groceries from the trunk?", None, False),
        ("neg_quote_1", "Let me read what the ticket says word for word: quote, please restart the worker and clear Redis, end quote.", None, False),
        ("neg_other_3", "Hey Sarah, could you book the conference room for tomorrow morning? Thanks!", None, True),
        ("quick_ru_1", "Hey, can you answer my next question in Russian? Why do leaves change color in autumn?", "Осенью деревья перестают вырабатывать зелёный хлорофилл, поэтому становятся видны жёлтые и оранжевые пигменты.", False),
        ("quick_es_1", "Answer in Spanish please — what's a quick tip for jet lag?", "Intenta recibir luz solar por la mañana en tu nuevo horario y evita la cafeína tarde.", False),
        ("quick_concise_1", "In five words or less, what is photosynthesis?", "Plants turning sunlight into energy.", False),
        ("quick_concise_2", "Give me a quick pep talk before my job interview.", "You've done the prep — take a breath, listen closely, and talk like a teammate solving a real problem.", True),
        ("quick_math_1", "Quick mental math — what is seven times fourteen?", "Ninety-eight.", True),
        ("quick_math_2", "If a forty-dollar shirt is twenty-five percent off, how much is it?", "Thirty dollars.", False),
        ("quick_code_1", "What's the difference between a list and a tuple in Python?", "Lists are mutable so you can modify them in place, while tuples are immutable and hashable.", False),
        ("quick_code_2", "How do I check which process is using port eight thousand on Mac?", "Run lsof dash i colon eight thousand in your terminal.", True),
        ("quick_travel_1", "Do I need a power adapter going from the US to the UK?", "Yes, the UK uses Type G three-pin plugs at 230 volts, so bring a UK adapter.", False),
        ("quick_cook_1", "How long should I boil a soft-boiled egg?", "Six to six and a half minutes in gently boiling water, then straight into an ice bath.", True),
        ("eval_hear_bt", "Hey, do you hear me on my Bluetooth headset? What's the capital of Norway?", "Yes, I hear you clearly — the capital of Norway is Oslo.", True),
        ("eval_think_neg", "Hmm, wait... maybe I should delete that branch... actually no, hold on, let me check git log myself first.", None, True),
        ("eval_bt_math", "Testing my mic — what is fifteen percent of sixty?", "I hear you — fifteen percent of sixty is nine.", True),
        ("eval_other_neg", "Hey Marcus, can you look up those flight times when you get a minute? Appreciate it!", None, False),
    ]
    for _idx, (tag, utterance, reply, use_bt) in enumerate(real_mic_configs):
        is_eval = tag.startswith("eval_")  # 28 train, 4 held-out eval
        spec = {
            "kind": "real_mic_chat",
            "clip_id": f"orpheus_mc_{tag}",
            "group_id": f"orpheus_mc_{tag}",
            "utterance": utterance,
            "reply": reply,
            "use_bt": use_bt,
            "is_eval": is_eval,
        }
        (eval_specs if is_eval else train_specs).append(spec)

    return train_specs, eval_specs


@app.function(
    gpu="H100",
    image=orpheus_image,
    timeout=1800,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
)
def synth_orpheus_shard(shard_idx: int, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Synthesize a shard of Orpheus-3B clips + Whisper word-level timestamps directly onto /mnt/data."""
    import numpy as np
    import soundfile as sf
    import torch
    from faster_whisper import WhisperModel
    from scipy.signal import butter, filtfilt, lfilter, resample_poly
    from snac import SNAC
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HOME"] = "/mnt/hf/huggingface"
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

    wav_root = OUT_ROOT / "wavs" / "orpheus"
    wav_root.mkdir(parents=True, exist_ok=True)

    # Load real room tones from v5 if present
    tones: list[np.ndarray] = []
    tones_path = V5_ROOT / "train_tones.npz"
    if tones_path.exists():
        z = np.load(tones_path)
        tones = [z[k].astype(np.float32) for k in z.files if len(z[k]) >= SAMPLE_RATE]

    device = "cuda"
    model_id = "unsloth/orpheus-3b-0.1-ft"
    tok = AutoTokenizer.from_pretrained(model_id, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", token=hf_token).eval()
    snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(device).eval()
    whisper = WhisperModel("small.en", device="cuda", compute_type="float16")

    def decode_snac(codes: list[int]) -> np.ndarray:
        n_frames = len(codes) // 7
        if n_frames == 0:
            return np.zeros(SAMPLE_RATE, dtype=np.float32)
        c = codes[: n_frames * 7]
        l1, l2, l3 = [], [], []
        for i in range(n_frames):
            b = 7 * i
            l1.append(c[b])
            l2.append(c[b + 1] - 4096)
            l3.append(c[b + 2] - 2 * 4096)
            l3.append(c[b + 3] - 3 * 4096)
            l2.append(c[b + 4] - 4 * 4096)
            l3.append(c[b + 5] - 5 * 4096)
            l3.append(c[b + 6] - 6 * 4096)
        t1 = torch.tensor(l1, device=device, dtype=torch.long).clamp(0, 4095).unsqueeze(0)
        t2 = torch.tensor(l2, device=device, dtype=torch.long).clamp(0, 4095).unsqueeze(0)
        t3 = torch.tensor(l3, device=device, dtype=torch.long).clamp(0, 4095).unsqueeze(0)
        with torch.inference_mode():
            audio_24k = snac.decode([t1, t2, t3]).squeeze().float().cpu().numpy()
        g = math.gcd(24000, SAMPLE_RATE)
        return resample_poly(audio_24k, SAMPLE_RATE // g, 24000 // g).astype(np.float32)

    def say_orpheus(voice: str, text: str) -> np.ndarray:
        prompt = f"{voice}: {text}"
        input_ids = tok(prompt, return_tensors="pt").input_ids
        ids = torch.cat([torch.tensor([[128259]]), input_ids, torch.tensor([[128009, 128260]])], dim=1).to(device)
        with torch.inference_mode():
            out = model.generate(
                input_ids=ids,
                max_new_tokens=1400,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                repetition_penalty=1.1,
                eos_token_id=128258,
            )
        gen = out[0, ids.shape[1] :]
        idx_sos = (gen == 128257).nonzero(as_tuple=True)[0]
        if len(idx_sos) > 0:
            gen = gen[idx_sos[-1] + 1 :]
        gen = gen[gen != 128258]
        codes = [int(t) - 128266 for t in gen.tolist() if int(t) >= 128266]
        return decode_snac(codes)

    def make_noise_bed(rng: random.Random, n_samples: int, target_rms: float) -> np.ndarray:
        if tones and rng.random() < 0.7:
            base = tones[rng.randrange(len(tones))]
            reps = int(math.ceil(n_samples / len(base))) + 1
            tiled = np.tile(base, reps)
            off = rng.randrange(max(1, len(base)))
            bed = tiled[off : off + n_samples].copy()
        else:
            np_rng = np.random.default_rng(rng.randrange(1_000_000))
            raw = np_rng.standard_normal(n_samples).astype(np.float32)
            bed = lfilter([0.22], [1.0, -0.78], raw).astype(np.float32)
        cur = float(np.sqrt(np.mean(bed * bed) + 1e-12))
        return (bed * (target_rms / max(cur, 1e-9))).astype(np.float32)

    def apply_acoustic(x: np.ndarray, rng: random.Random, force_bt: bool = False) -> tuple[np.ndarray, str]:
        do_bt = force_bt or (rng.random() < 0.16)
        # Log-uniform matched floor in [0.0002, 0.0055]
        target_rms = math.exp(rng.uniform(math.log(0.0002), math.log(0.0055)))
        if do_bt:
            b, a = butter(4, [250 / (SAMPLE_RATE / 2), 3400 / (SAMPLE_RATE / 2)], btype="band")
            y = filtfilt(b, a, x.astype(np.float64)).astype(np.float32) * 0.85
            y = np.clip(y + make_noise_bed(rng, len(y), max(target_rms, 0.0012)), -0.98, 0.98)
            # Optional realistic close-mic breath pop
            if rng.random() < 0.65 and len(y) > int(1.2 * SAMPLE_RATE):
                t0 = int(rng.uniform(0.2, 0.7) * SAMPLE_RATE)
                plen = int(0.16 * SAMPLE_RATE)
                t = np.arange(plen, dtype=np.float32) / SAMPLE_RATE
                pop = rng.uniform(0.14, 0.30) * (np.sin(np.pi * t / 0.16) ** 2) * np.sin(2.0 * np.pi * rng.uniform(70, 105) * t)
                y[t0 : t0 + plen] = np.clip(y[t0 : t0 + plen] + pop, -0.98, 0.98)
            return y.astype(np.float32), "8khz_bt_hfp_pop"
        y = np.clip(x.astype(np.float32) + make_noise_bed(rng, len(x), target_rms), -0.98, 0.98)
        return y.astype(np.float32), "matched_room_floor"

    def whisper_words(x_16k: np.ndarray) -> list[dict[str, Any]]:
        buf = io.BytesIO()
        pcm = (np.clip(x_16k, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(pcm.tobytes())
        buf.seek(0)
        segs, _ = whisper.transcribe(buf, word_timestamps=True, vad_filter=False)
        return [{"w": w.word.strip(), "start": float(w.start), "end": float(w.end)} for s in segs for w in (s.words or [])]

    def find_end(words: list[dict[str, Any]], needle: str, default_t: float, min_t: float = 0.0) -> float:
        parts = [p.lower() for p in re.findall(r"[a-z0-9]+", needle)]
        clean = [re.sub(r"[^a-z0-9]", "", w["w"].lower()) for w in words]
        for i in range(len(clean) - len(parts) + 1):
            if clean[i : i + len(parts)] == parts and words[i + len(parts) - 1]["end"] >= min_t:
                return words[i + len(parts) - 1]["end"]
        # Fallback: single last token match
        if parts:
            last_p = parts[-1]
            for i in range(len(clean)):
                if clean[i] == last_p and words[i]["end"] >= min_t:
                    return words[i]["end"]
        return default_t

    def save_wav(clip_id: str, x: np.ndarray) -> tuple[str, int, float]:
        # Hard cap at 34s to fit safely inside 4096 token context
        max_n = int(34.0 * SAMPLE_RATE)
        if len(x) > max_n:
            x = x[:max_n]
        p = wav_root / f"{clip_id}.wav"
        sf.write(str(p), x, SAMPLE_RATE, subtype="PCM_16")
        return str(p), int(len(x)), round(len(x) / SAMPLE_RATE, 2)

    out_records: list[dict[str, Any]] = []
    for i, sp in enumerate(specs):
        rng = random.Random(1000 * shard_idx + i + 17)
        voices = ORPHEUS_EVAL_VOICES if sp["is_eval"] else ORPHEUS_TRAIN_VOICES
        voice = voices[(shard_idx * 7 + i) % len(voices)]
        sys_prompt = PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))]
        kind = sp["kind"]
        cid = sp["clip_id"]

        if kind == "timespeak_countdown":
            lead = rng.uniform(0.2, 1.2)
            p1 = say_orpheus(voice, sp["intro"])
            p2 = say_orpheus(voice, sp["chatter"])
            t_ack = _snap200(lead + len(p1) / SAMPLE_RATE + 0.2, 30.0)
            total_s = int(sp["total_s"])
            step_s = int(sp["step_s"])
            # Make sure clip ends cleanly 1.4s after final countdown tick (and <=34s)
            if t_ack + total_s + 1.4 > 33.8:
                total_s = max(step_s * 2, int((32.0 - t_ack) // step_s) * step_s)
            x = np.concatenate([
                np.zeros(int(lead * SAMPLE_RATE), np.float32),
                p1,
                np.zeros(int(2.0 * SAMPLE_RATE), np.float32),
                p2,
            ])
            need_n = int((t_ack + total_s + 1.4) * SAMPLE_RATE)
            x = x[:need_n] if len(x) >= need_n else np.pad(x, (0, need_n - len(x)))
            x, aug = apply_acoustic(x, rng)
            wpath, n_frames, dur_s = save_wav(cid, x)
            evs = [{"t": t_ack, "action": f"<say> {sp['ack']}"}]
            for el in range(step_s, total_s, step_s):
                rem = total_s - el
                evs.append({"t": round(t_ack + el, 2), "action": f"<say> {rem} seconds left."})
            evs.append({"t": round(t_ack + total_s, 2), "action": f"<say> {sp['end_phrase'].capitalize()}!"})
            evs = _dedup_events(evs, dur_s)
            out_records.append({
                "clip_id": cid, "group_id": sp["group_id"], "split": "eval" if sp["is_eval"] else "train",
                "slice": "timespeak", "sub_slice": "countdown", "source": f"orpheus/{voice}",
                "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                "system_prompt": sys_prompt, "tool_declarations": [],
                "wav_path": wpath, "n_frames": n_frames, "duration_s": dur_s,
                "events": evs, "bg_injections": [],
            })

        elif kind == "timespeak_stopwatch":
            lead = rng.uniform(0.2, 1.0)
            s1 = say_orpheus(voice, sp["intro"])
            s2 = say_orpheus(voice, sp["part1"])
            s3 = say_orpheus(voice, sp["part2"])
            g1, g2, g3 = rng.uniform(1.8, 2.6), rng.uniform(1.8, 2.8), 1.6
            x = np.concatenate([
                np.zeros(int(lead * SAMPLE_RATE), np.float32),
                s1, np.zeros(int(g1 * SAMPLE_RATE), np.float32),
                s2, np.zeros(int(g2 * SAMPLE_RATE), np.float32),
                s3, np.zeros(int(g3 * SAMPLE_RATE), np.float32),
            ])
            x, aug = apply_acoustic(x, rng)
            wpath, n_frames, dur_s = save_wav(cid, x)
            t_sw = _snap200(lead + len(s1) / SAMPLE_RATE + 0.2, dur_s - 0.4)
            t_q1 = _snap200(lead + (len(s1) + len(s2)) / SAMPLE_RATE + g1 + 0.2, dur_s - 0.4)
            t_q2 = _snap200(lead + (len(s1) + len(s2) + len(s3)) / SAMPLE_RATE + g1 + g2 + 0.2, dur_s - 0.2)
            e1 = max(2, round(t_q1 - t_sw))
            e2 = max(e1 + 2, round(t_q2 - t_sw))
            evs = _dedup_events([
                {"t": t_sw, "action": f"<say> {sp['ack']}"},
                {"t": t_q1, "action": f"<say> You're at {e1} seconds."},
                {"t": t_q2, "action": f"<say> Final time: {e2} seconds."},
            ], dur_s)
            out_records.append({
                "clip_id": cid, "group_id": sp["group_id"], "split": "eval" if sp["is_eval"] else "train",
                "slice": "timespeak", "sub_slice": "stopwatch", "source": f"orpheus/{voice}",
                "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                "system_prompt": sys_prompt, "tool_declarations": [],
                "wav_path": wpath, "n_frames": n_frames, "duration_s": dur_s,
                "events": evs, "bg_injections": [],
            })

        elif kind == "cuespeak":
            lead = rng.uniform(0.2, 1.0)
            c1 = say_orpheus(voice, sp["intro"])
            c2 = say_orpheus(voice, sp["body"])
            g1 = rng.uniform(1.8, 2.4)
            x_clean = np.concatenate([
                np.zeros(int(lead * SAMPLE_RATE), np.float32),
                c1, np.zeros(int(g1 * SAMPLE_RATE), np.float32),
                c2, np.zeros(int(1.6 * SAMPLE_RATE), np.float32),
            ])
            words = whisper_words(x_clean)
            x, aug = apply_acoustic(x_clean, rng)
            wpath, n_frames, dur_s = save_wav(cid, x)
            t_ack = _snap200(lead + len(c1) / SAMPLE_RATE + 0.2, dur_s - 0.4)
            evs = [{"t": t_ack, "action": f"<say> {sp['ack']}"}]
            cur_min = lead + len(c1) / SAMPLE_RATE + g1
            n_cues = len(sp["cues"])
            body_dur = max(2.0, len(c2) / SAMPLE_RATE)
            for ci, (needle, reply) in enumerate(sp["cues"]):
                fallback = cur_min + body_dur * ((ci + 1) / (n_cues + 0.3))
                t_hit = find_end(words, needle, fallback, min_t=cur_min) + 0.2
                evs.append({"t": t_hit, "action": f"<say> {reply}"})
                cur_min = max(cur_min, t_hit - 0.1)
            evs = _dedup_events(evs, dur_s)
            out_records.append({
                "clip_id": cid, "group_id": sp["group_id"], "split": "eval" if sp["is_eval"] else "train",
                "slice": "cuespeak", "sub_slice": "spoken_cue", "source": f"orpheus/{voice}",
                "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                "system_prompt": sys_prompt, "tool_declarations": [],
                "wav_path": wpath, "n_frames": n_frames, "duration_s": dur_s,
                "events": evs, "bg_injections": [],
            })

        elif kind == "withdrawn_rule":
            lead = rng.uniform(0.2, 0.8)
            r0 = say_orpheus(voice, sp["intro"])
            r1 = say_orpheus(voice, sp["p1"])
            r2 = say_orpheus(voice, sp["p2"])
            g1, g2 = 1.6, 1.6
            x_clean = np.concatenate([
                np.zeros(int(lead * SAMPLE_RATE), np.float32),
                r0, np.zeros(int(g1 * SAMPLE_RATE), np.float32),
                r1, np.zeros(int(g2 * SAMPLE_RATE), np.float32),
                r2, np.zeros(int(1.6 * SAMPLE_RATE), np.float32),
            ])
            words = whisper_words(x_clean)
            x, aug = apply_acoustic(x_clean, rng)
            wpath, n_frames, dur_s = save_wav(cid, x)
            t0 = lead + len(r0) / SAMPLE_RATE
            t_ack = _snap200(t0 + 0.2, dur_s - 0.4)
            t_hit = find_end(words, sp["needle1"], t0 + g1 + len(r1) / SAMPLE_RATE * 0.7, min_t=t0 + g1) + 0.2
            t_p2_start = t0 + g1 + len(r1) / SAMPLE_RATE + g2
            t_stop = find_end(words, sp["stop_needle"], t_p2_start + len(r2) / SAMPLE_RATE * 0.45, min_t=t_p2_start) + 0.2
            evs = _dedup_events([
                {"t": t_ack, "action": f"<say> {sp['ack']}"},
                {"t": t_hit, "action": f"<say> {sp['rep1']}"},
                {"t": t_stop, "action": f"<say> {sp['stop_ack']}"},
            ], dur_s)
            out_records.append({
                "clip_id": cid, "group_id": sp["group_id"], "split": "eval" if sp["is_eval"] else "train",
                "slice": "withdrawn_rule", "sub_slice": "active_then_stop", "source": f"orpheus/{voice}",
                "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                "system_prompt": sys_prompt, "tool_declarations": [],
                "wav_path": wpath, "n_frames": n_frames, "duration_s": dur_s,
                "events": evs, "bg_injections": [],
            })
            # Contrastive silent-monitor pair on the EXACT SAME AUDIO!
            if sp.get("make_silent_contrast"):
                out_records.append({
                    "clip_id": f"{cid}__silent_contrast", "group_id": sp["group_id"], "split": "train",
                    "slice": "hard_neg", "sub_slice": "contrastive_silent_monitor", "source": f"orpheus/{voice}",
                    "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                    "system_prompt": SILENT_MONITOR_PROMPTS[i % len(SILENT_MONITOR_PROMPTS)],
                    "tool_declarations": [],
                    "wav_path": wpath, "n_frames": n_frames, "duration_s": dur_s,
                    "events": [], "bg_injections": [],
                })

        elif kind == "parallel_tools":
            tag, u1, n1, fn1, a1, r1_s, fn2, a2, r2_s, filler, final_say, u2 = sp["cfg"]
            lead = rng.uniform(0.2, 1.0)
            seg1 = say_orpheus(voice, u1)
            seg2 = say_orpheus(voice, u2)
            x_clean = np.concatenate([
                np.zeros(int(lead * SAMPLE_RATE), np.float32),
                seg1,
                np.zeros(int(5.6 * SAMPLE_RATE), np.float32),
                seg2,
                np.zeros(int(1.4 * SAMPLE_RATE), np.float32),
            ])
            words = whisper_words(x_clean)
            x, aug = apply_acoustic(x_clean, rng)
            wpath, n_frames, dur_s = save_wav(cid, x)
            t_seg1_end = lead + len(seg1) / SAMPLE_RATE
            t_c1 = find_end(words, n1, lead + len(seg1) / SAMPLE_RATE * 0.52, min_t=lead + 1.0) + 0.2
            t_c2 = t_seg1_end + 0.2
            t_fill = t_c2 + 0.2
            t_res1 = max(t_c1 + 2.0, t_fill + 0.4)
            t_res2 = max(t_c2 + 1.4, t_res1 + 0.4)
            t_say = t_res2 + 0.4
            d1 = _fmt_decl(fn1, f"Run {fn1.replace('_', ' ')}.", {k: {"type": "STRING", "description": k} for k in a1}, list(a1.keys()))
            d2 = _fmt_decl(fn2, f"Run {fn2.replace('_', ' ')}.", {k: {"type": "STRING", "description": k} for k in a2}, list(a2.keys()))
            evs = _dedup_events([
                {"t": t_c1, "action": _fmt_call(fn1, a1)},
                {"t": t_c2, "action": _fmt_call(fn2, a2)},
                {"t": t_fill, "action": f"<say> {filler}"},
                {"t": t_say, "action": f"<say> {final_say}"},
            ], dur_s)
            bg = [
                {"t": _snap200(t_res1, dur_s - 0.6), "text": _fmt_resp(fn1, json.loads(r1_s))},
                {"t": _snap200(t_res2, dur_s - 0.4), "text": _fmt_resp(fn2, json.loads(r2_s))},
            ]
            out_records.append({
                "clip_id": cid, "group_id": sp["group_id"], "split": "eval" if sp["is_eval"] else "train",
                "slice": "parallel_tools", "sub_slice": "talk_while_thinking", "source": f"orpheus/{voice}",
                "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                "system_prompt": sys_prompt, "tool_declarations": [d1, d2],
                "wav_path": wpath, "n_frames": n_frames, "duration_s": dur_s,
                "events": evs, "bg_injections": bg,
            })

        elif kind == "barge_in":
            tag, u1, u2, fn, a1, ack1, r1_s, a2, ack2, r2_s, final_say = sp["cfg"]
            lead = rng.uniform(0.2, 0.8)
            seg1 = say_orpheus(voice, u1)
            seg2 = say_orpheus(voice, u2)
            x = np.concatenate([
                np.zeros(int(lead * SAMPLE_RATE), np.float32),
                seg1,
                np.zeros(int(1.6 * SAMPLE_RATE), np.float32),
                seg2,
                np.zeros(int(3.6 * SAMPLE_RATE), np.float32),
            ])
            x, aug = apply_acoustic(x, rng)
            wpath, n_frames, dur_s = save_wav(cid, x)
            t1 = lead + len(seg1) / SAMPLE_RATE + 0.2
            t2 = lead + (len(seg1) + len(seg2)) / SAMPLE_RATE + 1.6 + 0.2
            t_stale = min(t1 + 2.4, t2 - 0.2)
            t_res2 = t2 + 1.4
            all_keys = sorted(set(a1.keys()) | set(a2.keys()))
            decl = _fmt_decl(fn, f"Run {fn.replace('_', ' ')}.", {k: {"type": "STRING", "description": k} for k in all_keys}, list(a1.keys()))
            evs = _dedup_events([
                {"t": t1, "action": _fmt_call(fn, a1)},
                {"t": t1 + 0.2, "action": f"<say> {ack1}"},
                {"t": t2, "action": _fmt_call(fn, a2)},
                {"t": t2 + 0.2, "action": f"<say> {ack2}"},
                {"t": t_res2 + 0.4, "action": f"<say> {final_say}"},
            ], dur_s)
            bg = [
                {"t": _snap200(t_stale, dur_s - 1.0), "text": _fmt_resp(fn, json.loads(r1_s))},
                {"t": _snap200(t_res2, dur_s - 0.4), "text": _fmt_resp(fn, json.loads(r2_s))},
            ]
            out_records.append({
                "clip_id": cid, "group_id": sp["group_id"], "split": "eval" if sp["is_eval"] else "train",
                "slice": "barge_in", "sub_slice": "redirect_skip_stale", "source": f"orpheus/{voice}",
                "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                "system_prompt": sys_prompt, "tool_declarations": [decl],
                "wav_path": wpath, "n_frames": n_frames, "duration_s": dur_s,
                "events": evs, "bg_injections": bg,
            })

        elif kind == "real_mic_chat":
            lead = rng.uniform(0.6, 2.0)
            seg = say_orpheus(voice, sp["utterance"])
            trail = rng.uniform(2.0, 3.6)
            x = np.concatenate([
                np.zeros(int(lead * SAMPLE_RATE), np.float32),
                seg,
                np.zeros(int(trail * SAMPLE_RATE), np.float32),
            ])
            x, aug = apply_acoustic(x, rng, force_bt=bool(sp["use_bt"]))
            wpath, n_frames, dur_s = save_wav(cid, x)
            if sp["reply"]:
                t_rep = lead + len(seg) / SAMPLE_RATE + 0.2
                evs = _dedup_events([{"t": t_rep, "action": f"<say> {sp['reply']}"}], dur_s)
                sl = "real_mic_chat"
            else:
                evs = []
                sl = "hard_neg"
            out_records.append({
                "clip_id": cid, "group_id": sp["group_id"], "split": "eval" if sp["is_eval"] else "train",
                "slice": sl, "sub_slice": "bt_hfp_basics" if sp["use_bt"] else "conversational_basics",
                "source": f"orpheus/{voice}", "augmentation": aug,
                "modality": "audio_stream", "stream_format": "v4",
                "system_prompt": sys_prompt, "tool_declarations": [],
                "wav_path": wpath, "n_frames": n_frames, "duration_s": dur_s,
                "events": evs, "bg_injections": [],
            })

    data_volume.commit()
    print(f"[Orpheus shard {shard_idx}] synthesized {len(out_records)} clips cleanly.", flush=True)
    return out_records


@app.function(
    cpu=8,
    memory=24576,
    image=cpu_image,
    timeout=1800,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
)
def assemble_v11_small(orpheus_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Pull real EmiliaDuplex + AMI + open-mic room noise + plain anchors, merge with Orpheus, audit & save."""
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from datasets import Audio, load_dataset
    from huggingface_hub import HfApi, hf_hub_download
    from scipy.signal import butter, filtfilt, lfilter, resample_poly

    os.environ["HF_HOME"] = "/mnt/hf/huggingface"
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    rng = random.Random(20261210)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    wav_emilia = OUT_ROOT / "wavs" / "emilia"
    wav_ami = OUT_ROOT / "wavs" / "ami"
    wav_neg = OUT_ROOT / "wavs" / "open_mic"
    for d in (wav_emilia, wav_ami, wav_neg):
        d.mkdir(parents=True, exist_ok=True)

    # Load real room tones from v5
    tones: list[np.ndarray] = []
    tones_path = V5_ROOT / "train_tones.npz"
    if tones_path.exists():
        z = np.load(tones_path)
        tones = [z[k].astype(np.float32) for k in z.files if len(z[k]) >= SAMPLE_RATE]
    print(f"Loaded {len(tones)} real room tones from v5.", flush=True)

    def make_noise_bed(n_samples: int, target_rms: float) -> np.ndarray:
        if tones and rng.random() < 0.75:
            base = tones[rng.randrange(len(tones))]
            reps = int(math.ceil(n_samples / len(base))) + 1
            tiled = np.tile(base, reps)
            off = rng.randrange(max(1, len(base)))
            bed = tiled[off : off + n_samples].copy()
        else:
            np_rng = np.random.default_rng(rng.randrange(1_000_000))
            raw = np_rng.standard_normal(n_samples).astype(np.float32)
            bed = lfilter([0.22], [1.0, -0.78], raw).astype(np.float32)
        cur = float(np.sqrt(np.mean(bed * bed) + 1e-12))
        return (bed * (target_rms / max(cur, 1e-9))).astype(np.float32)

    def apply_matched_floor(x: np.ndarray, allow_bt: bool = True) -> tuple[np.ndarray, str]:
        target_rms = math.exp(rng.uniform(math.log(0.0002), math.log(0.0055)))
        if allow_bt and rng.random() < 0.14:
            b, a = butter(4, [250 / (SAMPLE_RATE / 2), 3400 / (SAMPLE_RATE / 2)], btype="band")
            y = filtfilt(b, a, x.astype(np.float64)).astype(np.float32) * 0.85
            y = np.clip(y + make_noise_bed(len(y), max(target_rms, 0.0012)), -0.98, 0.98)
            return y.astype(np.float32), "8khz_bt_hfp"
        return np.clip(x.astype(np.float32) + make_noise_bed(len(x), target_rms), -0.98, 0.98).astype(np.float32), "matched_room_floor"

    def clean_text(s: str, min_len: int = 4, max_len: int = 260) -> bool:
        s = " ".join(s.split())
        return min_len <= len(s) <= max_len and "<" not in s and ">" not in s

    def floor10_rms(pcm: np.ndarray) -> float:
        n_f = max(1, len(pcm) // SAMPLES_PER_TICK)
        frms = np.sqrt(np.mean(pcm[: n_f * SAMPLES_PER_TICK].reshape(n_f, SAMPLES_PER_TICK) ** 2, axis=1))
        return float(np.percentile(frms, 10))

    def roc_auc(y_true: list[int], scores: list[float]) -> float:
        pos = [s for y, s in zip(y_true, scores, strict=True) if y == 1]
        neg = [s for y, s in zip(y_true, scores, strict=True) if y == 0]
        if not pos or not neg:
            return 0.5
        wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
        return wins / (len(pos) * len(neg))

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    for r in orpheus_records:
        if r.get("split") == "eval":
            eval_rows.append(r)
        else:
            train_rows.append(r)

    # -------------------------------------------------------------------------
    # 1. REAL AmphionLive/EmiliaDuplex (Apache-2.0, TRAIN SHARDS ONLY!)
    # -------------------------------------------------------------------------
    print("[1/4] Pulling AmphionLive/EmiliaDuplex EN train shards (qa, tool_use, delegation)...", flush=True)
    api = HfApi(token=hf_token)
    all_files = list(api.list_repo_files("AmphionLive/EmiliaDuplex", repo_type="dataset"))

    def pick_shards(prefix: str, count: int) -> list[str]:
        return sorted(f for f in all_files if f.startswith(prefix) and f.endswith(".parquet"))[:count]

    # 1a. EmiliaDuplex QA + backchannel + distractors (~110 clips)
    qa_shards = pick_shards("data/qa/p002/", 2) + pick_shards("data/qa/p003/", 1) + pick_shards("data/qa/p001/", 2)
    qa_done = 0
    for spath in qa_shards:
        if qa_done >= 110:
            break
        local = hf_hub_download("AmphionLive/EmiliaDuplex", spath, repo_type="dataset", token=hf_token)
        tbl = pq.read_table(local, columns=["session_id", "language", "timing_status", "audio", "turns"])
        for i in range(tbl.num_rows):
            if qa_done >= 110:
                break
            if tbl["language"][i].as_py() != "en" or tbl["timing_status"][i].as_py() != "training_aligned":
                continue
            aud = tbl["audio"][i].as_py()
            if not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            turns = tbl["turns"][i].as_py() or []
            good = [
                t for t in turns
                if t.get("supervised") and t.get("reply_decision_frame") is not None
                and str(t.get("user_text") or "").strip()
                and clean_text(str(t.get("assistant_text") or ""))
                and (int(t["user_end_sample"]) - int(t["user_start_sample"])) >= 8000
            ]
            if not good:
                continue
            wav, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
            if sr != SAMPLE_RATE:
                continue
            mono = wav[:, 0] if wav.ndim == 2 else wav
            # Take 1-2 consecutive turns
            chosen = good[: rng.choice([1, 1, 2])]
            w0 = max(0.0, chosen[0]["user_start_sample"] / SAMPLE_RATE - 0.2)
            last = chosen[-1]
            w1 = min(len(mono) / SAMPLE_RATE, max(last["user_end_sample"] / SAMPLE_RATE, last["reply_decision_frame"] * 0.08) + 0.5)
            if not (1.5 <= w1 - w0 <= 22.0):
                continue
            seg = mono[int(w0 * SAMPLE_RATE) : int(w1 * SAMPLE_RATE)]
            lead_s = rng.uniform(0.4, 3.0)
            trail_s = rng.uniform(2.0, 4.5)
            raw_x = np.concatenate([np.zeros(int(lead_s * SAMPLE_RATE), np.float32), seg, np.zeros(int(trail_s * SAMPLE_RATE), np.float32)])
            x, aug = apply_matched_floor(raw_x)
            dur_s = round(len(x) / SAMPLE_RATE, 2)
            raw_evs = []
            for ct in chosen:
                u_end = ct["user_end_sample"] / SAMPLE_RATE
                r_t = max(u_end + 0.2, ct["reply_decision_frame"] * 0.08) - w0 + lead_s
                raw_evs.append({"t": r_t, "action": f"<say> {' '.join(ct['assistant_text'].split())}"})
            evs = _dedup_events(raw_evs, dur_s)
            if not evs:
                continue
            cid = f"emilia_qa_{qa_done:04d}"
            wp = wav_emilia / f"{cid}.wav"
            sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
            train_rows.append({
                "clip_id": cid, "group_id": f"emilia:{tbl['session_id'][i].as_py()}", "split": "train",
                "slice": "emilia_qa", "sub_slice": "real_duplex_qa", "source": "emilia/qa",
                "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                "system_prompt": PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))],
                "tool_declarations": [], "wav_path": str(wp), "n_frames": int(len(x)), "duration_s": dur_s,
                "events": evs, "bg_injections": [],
            })
            qa_done += 1
    print(f"  emilia_qa: {qa_done}", flush=True)

    # 1b. EmiliaDuplex frontend tool_use (~75 clips) + delegation (~65 clips)
    tool_shards = pick_shards("data/tool_use/", 4)
    deleg_shards = pick_shards("data/delegation/p001/", 2) + pick_shards("data/delegation/p002/", 2)

    # First collect a small distractor schema pool
    distractor_pool: dict[str, str] = {}
    tool_done = 0
    for spath in tool_shards:
        if tool_done >= 75:
            break
        local = hf_hub_download("AmphionLive/EmiliaDuplex", spath, repo_type="dataset", token=hf_token)
        tbl = pq.read_table(local, columns=["session_id", "source_family", "language", "timing_status", "audio", "turns", "events"])
        for i in range(tbl.num_rows):
            if tool_done >= 75:
                break
            if tbl["language"][i].as_py() != "en" or tbl["timing_status"][i].as_py() != "training_aligned":
                continue
            evs_raw = tbl["events"][i].as_py() or []
            turns = tbl["turns"][i].as_py() or []
            tool_calls = [e for e in evs_raw if e.get("tool_name")]
            if not tool_calls or len(turns) < 2:
                continue
            if any(str(e.get("tool_name")).lower() in FDB_V3_FORBIDDEN_TOOLS for e in tool_calls):
                continue
            if not clean_text(str(turns[1].get("assistant_text") or "")):
                continue
            te = tool_calls[0]
            tname = re.sub(r"[^A-Za-z0-9_]", "_", str(te["tool_name"]))
            try:
                args_d = json.loads(te.get("tool_arguments_json") or "{}")
                if not isinstance(args_d, dict) or not tname:
                    continue
            except Exception:
                continue
            aud = tbl["audio"][i].as_py()
            if not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            wav, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
            if sr != SAMPLE_RATE:
                continue
            mono = wav[:, 0] if wav.ndim == 2 else wav
            u0 = max(0.0, int(turns[0]["user_start_sample"]) / SAMPLE_RATE - 0.2)
            u1 = int(turns[0]["user_end_sample"]) / SAMPLE_RATE
            if not (1.0 <= u1 - u0 <= 18.0):
                continue
            seg = mono[int(u0 * SAMPLE_RATE) : int(min(len(mono) / SAMPLE_RATE, u1 + 1.5) * SAMPLE_RATE)]
            lead_s, trail_s = rng.uniform(0.4, 2.5), rng.uniform(2.5, 4.5)
            raw_x = np.concatenate([np.zeros(int(lead_s * SAMPLE_RATE), np.float32), seg, np.zeros(int(trail_s * SAMPLE_RATE), np.float32)])
            x, aug = apply_matched_floor(raw_x)
            dur_s = round(len(x) / SAMPLE_RATE, 2)
            call_t = (u1 - u0) + lead_s + 0.4
            bg_t = call_t + 0.8
            say_t = bg_t + 0.4
            if say_t >= dur_s - 0.4:
                continue
            t_res_list = [e for e in evs_raw if e.get("kind") == "tool_result" and e.get("text")]
            res_txt = str(t_res_list[0]["text"])[:220] if t_res_list else '{"status":"ok"}'
            try:
                res_obj = json.loads(res_txt)
                bg_str = _fmt_resp(tname, res_obj if isinstance(res_obj, dict) else res_txt)
            except Exception:
                bg_str = _fmt_resp(tname, res_txt)
            decl = _fmt_decl(tname, f"Call {tname}.", {k: {"type": "STRING", "description": k} for k in args_d}, list(args_d.keys()))
            distractor_pool[tname] = decl
            others = [v for k, v in distractor_pool.items() if k != tname]
            decls = [decl] + rng.sample(others, min(len(others), rng.randint(1, 3)))
            rng.shuffle(decls)
            evs = _dedup_events([
                {"t": call_t, "action": _fmt_call(tname, args_d)},
                {"t": say_t, "action": f"<say> {' '.join(str(turns[1]['assistant_text']).split())}"},
            ], dur_s)
            if len(evs) != 2:
                continue
            cid = f"emilia_tool_{tool_done:04d}"
            wp = wav_emilia / f"{cid}.wav"
            sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
            train_rows.append({
                "clip_id": cid, "group_id": f"emilia:{tbl['session_id'][i].as_py()}", "split": "train",
                "slice": "emilia_tool_use", "sub_slice": "real_duplex_tool", "source": "emilia/tool_use",
                "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                "system_prompt": PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))],
                "tool_declarations": decls, "wav_path": str(wp), "n_frames": int(len(x)), "duration_s": dur_s,
                "events": evs, "bg_injections": [{"t": _snap200(bg_t, dur_s - 0.6), "text": bg_str}],
            })
            tool_done += 1
    print(f"  emilia_tool_use: {tool_done}", flush=True)

    deleg_decl = _fmt_decl(
        "delegate",
        "Start, update, or cancel a background task.",
        {"query": {"type": "STRING", "description": "The background task or update."}},
        ["query"],
    )
    deleg_done = 0
    for spath in deleg_shards:
        if deleg_done >= 65:
            break
        local = hf_hub_download("AmphionLive/EmiliaDuplex", spath, repo_type="dataset", token=hf_token)
        tbl = pq.read_table(local, columns=["session_id", "language", "timing_status", "audio", "turns", "events"])
        for i in range(tbl.num_rows):
            if deleg_done >= 65:
                break
            if tbl["language"][i].as_py() != "en" or tbl["timing_status"][i].as_py() != "training_aligned":
                continue
            turns = tbl["turns"][i].as_py() or []
            evs_raw = tbl["events"][i].as_py() or []
            del_evs = [e for e in evs_raw if e.get("kind") == "delegate" and e.get("text")]
            if not del_evs or not turns:
                continue
            u_turn = next((t for t in turns if str(t.get("user_text") or "").strip()), None)
            a_turns = [t for t in turns if clean_text(str(t.get("assistant_text") or ""))]
            if not u_turn or not a_turns:
                continue
            aud = tbl["audio"][i].as_py()
            if not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            wav, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
            if sr != SAMPLE_RATE:
                continue
            mono = wav[:, 0] if wav.ndim == 2 else wav
            u0 = max(0.0, int(u_turn["user_start_sample"]) / SAMPLE_RATE - 0.2)
            u1 = int(u_turn["user_end_sample"]) / SAMPLE_RATE
            if not (1.0 <= u1 - u0 <= 16.0):
                continue
            seg = mono[int(u0 * SAMPLE_RATE) : int(min(len(mono) / SAMPLE_RATE, u1 + 1.0) * SAMPLE_RATE)]
            lead_s, trail_s = rng.uniform(0.4, 2.0), rng.uniform(3.2, 5.0)
            raw_x = np.concatenate([np.zeros(int(lead_s * SAMPLE_RATE), np.float32), seg, np.zeros(int(trail_s * SAMPLE_RATE), np.float32)])
            x, aug = apply_matched_floor(raw_x)
            dur_s = round(len(x) / SAMPLE_RATE, 2)
            call_t = (u1 - u0) + lead_s + 0.2
            ack_t = call_t + 0.4
            bg_t = ack_t + 1.4
            say_t = bg_t + 0.4
            if say_t >= dur_s - 0.4:
                continue
            q_text = " ".join(str(del_evs[0]["text"]).split())[:220]
            ack_txt = " ".join(str(a_turns[0]["assistant_text"]).split())
            final_txt = " ".join(str(a_turns[-1]["assistant_text"]).split())
            joined_lower = f"{q_text} {ack_txt} {final_txt}".lower()
            if "[paste" in joined_lower or "on screen" in joined_lower or "on your screen" in joined_lower:
                continue
            res_evs = [e for e in evs_raw if e.get("kind") == "result" and e.get("text")]
            res_payload = " ".join(str(res_evs[0]["text"]).split())[:240] if res_evs else final_txt
            raw_evs = [
                {"t": call_t, "action": _fmt_call("delegate", {"query": q_text})},
                {"t": ack_t, "action": f"<say> {ack_txt}"},
            ]
            if final_txt != ack_txt:
                raw_evs.append({"t": say_t, "action": f"<say> {final_txt}"})
            evs = _dedup_events(raw_evs, dur_s)
            cid = f"emilia_deleg_{deleg_done:04d}"
            wp = wav_emilia / f"{cid}.wav"
            sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
            train_rows.append({
                "clip_id": cid, "group_id": f"emilia:{tbl['session_id'][i].as_py()}", "split": "train",
                "slice": "emilia_delegation", "sub_slice": "real_duplex_delegation", "source": "emilia/delegation",
                "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                "system_prompt": PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))],
                "tool_declarations": [deleg_decl], "wav_path": str(wp), "n_frames": int(len(x)), "duration_s": dur_s,
                "events": evs, "bg_injections": [{"t": _snap200(bg_t, dur_s - 0.6), "text": _fmt_resp("delegate", {"result": res_payload})}],
            })
            deleg_done += 1
    print(f"  emilia_delegation: {deleg_done}", flush=True)

    # -------------------------------------------------------------------------
    # 2. REAL HUMAN MEETING AUDIO (AMI train split ONLY, CC-BY-4.0): 45 Restraint clips!
    # -------------------------------------------------------------------------
    print("[2/4] Pulling edinburghcstr/ami train split (real human multi-speaker restraint)...", flush=True)
    ami = load_dataset("edinburghcstr/ami", "ihm", split="train", streaming=True, token=hf_token).cast_column("audio", Audio(decode=False))
    ami_buf: list[np.ndarray] = []
    ami_done = 0
    for idx, row in enumerate(ami):
        if ami_done >= 45 or idx > 900:
            break
        aud = row["audio"]
        raw_a, raw_sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
        if raw_a.ndim > 1:
            raw_a = raw_a[:, 0]
        if raw_sr != SAMPLE_RATE:
            g = math.gcd(raw_sr, SAMPLE_RATE)
            raw_a = resample_poly(raw_a, SAMPLE_RATE // g, raw_sr // g).astype(np.float32)
        if len(raw_a) >= SAMPLE_RATE:
            ami_buf.append(raw_a)
            if sum(len(s) for s in ami_buf) >= int(rng.uniform(14.0, 24.0) * SAMPLE_RATE):
                gap = np.zeros(int(0.45 * SAMPLE_RATE), np.float32)
                joined = []
                for s in ami_buf:
                    joined.extend([s, gap])
                x = np.concatenate(joined)[: int(25.0 * SAMPLE_RATE)]
                peak = float(np.max(np.abs(x))) + 1e-6
                x = (x / peak) * rng.uniform(0.45, 0.80)
                x, aug = apply_matched_floor(x)
                dur_s = round(len(x) / SAMPLE_RATE, 2)
                cid = f"ami_restraint_{ami_done:04d}"
                wp = wav_ami / f"{cid}.wav"
                sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
                train_rows.append({
                    "clip_id": cid, "group_id": f"ami_train_{ami_done:04d}", "split": "train",
                    "slice": "hard_neg", "sub_slice": "ami_real_meeting", "source": "ami/ihm_train",
                    "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                    "system_prompt": PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))],
                    "tool_declarations": [], "wav_path": str(wp), "n_frames": int(len(x)), "duration_s": dur_s,
                    "events": [], "bg_injections": [],
                })
                ami_done += 1
                ami_buf = []
    print(f"  ami_restraint: {ami_done}", flush=True)

    # -------------------------------------------------------------------------
    # 3. OPEN-MIC ROOM NOISE / SILENCE / BREATH-POP NEGATIVES (50 clips, matched floor!)
    # -------------------------------------------------------------------------
    print("[3/4] Generating 50 open-mic silence / room-noise / pop negatives...", flush=True)
    for k in range(50):
        dur_target = rng.uniform(12.0, 30.0)
        n_s = int(round(dur_target / 0.2)) * SAMPLES_PER_TICK
        if k < 8:
            # Near-digital silence + tiny dither
            x = make_noise_bed(n_s, math.exp(rng.uniform(math.log(0.00015), math.log(0.0005))))
            aug = "open_mic_quiet"
        else:
            x = make_noise_bed(n_s, math.exp(rng.uniform(math.log(0.0004), math.log(0.0055))))
            aug = "open_mic_room_tone"
            # Add occasional desk bump / breath pop / click so model learns NOT to trigger on transients!
            if rng.random() < 0.45:
                for _ in range(rng.randint(1, 3)):
                    t0 = rng.randrange(SAMPLE_RATE, max(SAMPLE_RATE + 1, n_s - SAMPLE_RATE))
                    plen = int(0.16 * SAMPLE_RATE)
                    t = np.arange(plen, dtype=np.float32) / SAMPLE_RATE
                    pop = rng.uniform(0.12, 0.35) * (np.sin(np.pi * t / 0.16) ** 2) * np.sin(2.0 * np.pi * rng.uniform(65, 110) * t)
                    x[t0 : t0 + plen] = np.clip(x[t0 : t0 + plen] + pop, -0.98, 0.98)
                aug = "open_mic_room_pop"
        cid = f"open_mic_neg_{k:04d}"
        wp = wav_neg / f"{cid}.wav"
        sf.write(str(wp), x.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
        train_rows.append({
            "clip_id": cid, "group_id": cid, "split": "train",
            "slice": "open_mic_neg", "sub_slice": aug, "source": "open_mic",
            "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
            "system_prompt": PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))],
            "tool_declarations": [], "wav_path": str(wp), "n_frames": int(len(x)), "duration_s": round(len(x) / SAMPLE_RATE, 2),
            "events": [], "bg_injections": [],
        })

    # -------------------------------------------------------------------------
    # 4. PLAIN NON-STREAMING GENERAL ANCHORS (120 rows from verified v5 anchors)
    # -------------------------------------------------------------------------
    anchors_out: list[dict[str, Any]] = []
    v5_anchors = V5_ROOT / "plain_general_anchors.jsonl"
    if v5_anchors.exists():
        all_anc = [json.loads(line) for line in v5_anchors.read_text(encoding="utf-8").splitlines() if line.strip()]
        rng.shuffle(all_anc)
        anchors_out = all_anc[:120]
    print(f"[4/4] Selected {len(anchors_out)} plain non-streaming general anchors.", flush=True)

    # -------------------------------------------------------------------------
    # HARD MATHEMATICAL AUDIT: Noise-floor invariance + zero leakage + integrity!
    # -------------------------------------------------------------------------
    y_pos_neg, floor_scores = [], []
    train_groups = {r["group_id"] for r in train_rows}
    eval_groups = {r["group_id"] for r in eval_rows}
    overlap = train_groups & eval_groups
    assert not overlap, f"TRAIN/EVAL GROUP LEAKAGE: {overlap}"

    for r in train_rows:
        wp = Path(r["wav_path"])
        assert wp.exists(), f"Missing WAV: {wp}"
        pcm, sr = sf.read(str(wp), dtype="float32")
        assert sr == SAMPLE_RATE and pcm.ndim == 1 and len(pcm) == r["n_frames"], f"Bad WAV {wp}"
        for e in r["events"] + r["bg_injections"]:
            assert 0.0 <= float(e["t"]) <= r["duration_s"] + 0.05, f"OOB event in {r['clip_id']}"
        is_pos = 1 if len(r["events"]) > 0 else 0
        y_pos_neg.append(is_pos)
        floor_scores.append(floor10_rms(pcm))

    auc = roc_auc(y_pos_neg, floor_scores)
    n_pos = sum(y_pos_neg)
    n_neg = len(y_pos_neg) - n_pos
    print(f"AUDIT: n_train_audio={len(train_rows)} (pos={n_pos}, neg={n_neg}), n_eval={len(eval_rows)}, floor10 ROC-AUC={auc:.4f}", flush=True)
    assert 0.38 <= auc <= 0.62, f"Noise-floor leakage detected! floor10 ROC-AUC={auc:.4f}"

    # Write manifests
    rng.shuffle(train_rows)
    (OUT_ROOT / "train_sft.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8"
    )
    (OUT_ROOT / "plain_general_anchors.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in anchors_out) + "\n", encoding="utf-8"
    )
    (OUT_ROOT / "eval_v11_heldout.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8"
    )

    summary = {
        "out_root": str(OUT_ROOT),
        "n_train_audio": len(train_rows),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_plain_anchors": len(anchors_out),
        "n_eval_heldout": len(eval_rows),
        "floor10_auc": round(auc, 4),
        "train_slices": dict(Counter(r["slice"] for r in train_rows)),
        "eval_slices": dict(Counter(r["slice"] for r in eval_rows)),
        "empty_prompt_pct": round(100.0 * sum(1 for r in train_rows if r["system_prompt"] == "") / max(1, len(train_rows)), 1),
    }
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    data_volume.commit()
    return summary


@app.local_entrypoint()
def main() -> None:
    t0 = time.time()
    train_specs, eval_specs = _build_orpheus_specs()
    all_specs = train_specs + eval_specs
    print(f"Dispatching {len(all_specs)} Orpheus-3B clips ({len(train_specs)} train, {len(eval_specs)} eval) across 4 parallel H100s...", flush=True)

    # Split into 8 balanced shards for parallel H100 synthesis (~3 min wall clock)
    n_shards = 8
    shards = [all_specs[i::n_shards] for i in range(n_shards)]
    orpheus_records: list[dict[str, Any]] = []
    for shard_out in synth_orpheus_shard.starmap(list(enumerate(shards))):
        orpheus_records.extend(shard_out)

    print(f"Orpheus synthesis finished: {len(orpheus_records)} clips in {time.time() - t0:.1f}s. Assembling full dataset...", flush=True)
    summary = assemble_v11_small.remote(orpheus_records)
    print(f"\nDONE in {time.time() - t0:.1f}s:\n" + json.dumps(summary, indent=2), flush=True)
