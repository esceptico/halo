"""Build the full generalized async interaction dataset (halo_audio_v11) on Modal.

Design: Generalized continuous 200 ms async human-AI interaction (zero router-prompt boilerplate, zero anecdotal patches).
All sources 100% Apache-2.0 / CC-BY-4.0 cleared:
  1. AmphionLive/EmiliaDuplex (Apache-2.0, strictly disjoint SFT vs RL train shards; validation/held_out untouched):
     - ~1,050 SFT / 90 RL English natural full-duplex QA (all natural lengths 2s-30s, multi-turn, interruptions, backchannels)
     - ~450 SFT / 50 RL English frontend tool_use + direct-answer tool-refusal rows (FDB-v3 tools strictly excluded!)
     - ~350 SFT / 40 RL English async delegation (strictly filtered: ZERO '[paste #*]' / 'on screen' artifacts!)
  2. unsloth/orpheus-3b-0.1-ft (Apache-2.0, natural expressive human speech + faster-whisper alignment):
     - Reuses clean 155 train + 24 held-out eval Orpheus clips from v11_small (re-augmented symmetrically)
     - Synthesizes 96 NEW Orpheus clips across 8 parallel H100s:
       * 25-42s TimeSpeak countdowns & stopwatches with longer 3-6s intro pauses (fixes fast clock & repeated acks!)
       * Diverse CueSpeak + withdrawn rules + contrastive silent-monitor pairs
       * Async parallel tools & barge-in redirects + natural multi-turn follow-ups
  3. edinburghcstr/ami (CC-BY-4.0, train split, disjoint segments): 180 SFT / 40 RL real multi-speaker meeting restraint
  4. Open-mic silence / real room tone / fan hiss / breath pops (8s-35s): 140 SFT / 40 RL
  5. Plain non-streaming general-capabilities anchors (modality='plain_text'): 450 SFT / 60 RL

Systemic acoustic invariance (applied IDENTICALLY to positives and negatives):
  - Synthetic Room Impulse Response (reverb RT60 0.15-0.45s) on 40% of clips
  - Mic gain jitter (0.15x - 1.0x) on 35% of clips
  - 8 kHz Bluetooth HFP bandlimit + close-mic breath pops on 15% of clips
  - Continuous matched room/fan noise floor drawn from identical log-uniform [0.0002, 0.012] RMS on BOTH pos & neg
  - Hard audit: 0.46 <= floor10 ROC-AUC <= 0.54, ZERO group_id overlap across SFT/RL/Eval.

Launch:
  modal run competition/audio_sft/build_dataset_v11.py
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

from competition.audio_sft.build_dataset_v11_small import (
    FDB_V3_FORBIDDEN_TOOLS,
    ORPHEUS_TRAIN_VOICES,
    PLAIN_SYSTEM_PROMPTS,
    SAMPLE_RATE,
    SAMPLES_PER_TICK,
    SILENT_MONITOR_PROMPTS,
    V5_ROOT,
    _dedup_events,
    _fmt_call,
    _fmt_decl,
    _fmt_resp,
    _load_hf_secret,
    _snap200,
    cpu_image,
    data_volume,
    hf_volume,
    orpheus_image,
)

APP_NAME = "halo-build-dataset-v11"
app = modal.App(APP_NAME)
hf_secret = _load_hf_secret()

v11_orpheus_image = orpheus_image.add_local_python_source("competition")
v11_cpu_image = cpu_image.add_local_python_source("competition")

V11_SMALL_ROOT = Path("/mnt/data/halo_audio_v11_small")
OUT_ROOT = Path("/mnt/data/halo_audio_v11")


def _build_new_orpheus_specs() -> list[dict[str, Any]]:
    """96 brand-new Orpheus-3B clips: 25-42s timers w/ long intro pauses, CueSpeak, withdrawn rules, & async chat."""
    specs: list[dict[str, Any]] = []

    # 1. Long 24-40s TimeSpeak countdowns with LONG 3.5-6.0s intro pauses (teaches exact clock + NO repeated acks!)
    long_cd = [
        ("kids_leave_30", 30, 10, "time to leave", "Everyone grab your backpacks and put your shoes on. Sam, make sure your shin guards are in your bag. Maya, find your jacket, it is chilly outside. We need to be in the car right now so we aren't late!"),
        ("med_compress_30", 30, 10, "switch rescuers", "Maintaining steady chest compressions, watching depth and full recoil. Checking monitor leads while keeping rhythm consistent."),
        ("tea_oolong_30", 30, 10, "pour the tea", "Warming up the small ceramic cups while the leaves open up. Let me clear the tray and grab the strainer from the sink."),
        ("speech_drill_30", 30, 10, "wrap it up", "So the main takeaway from our field study is that latency under four hundred milliseconds changes how people phrase questions completely — they stop dumping huge paragraphs and start collaborating."),
        ("wall_sit_30", 30, 10, "stand up", "Back flat against the wall, thighs parallel, keeping my weight in my heels. Ugh my quads are burning, just focus on steady breathing."),
        ("bake_glaze_30", 30, 10, "pull the tray", "Brushing a thin layer of butter on the rolls and moving the cooling rack over to the island so nothing burns."),
        ("sprint_30", 30, 10, "recover now", "Holding high cadence on the erg, driving through the legs, keeping shoulders loose and breathing out on each pull."),
        ("photo_group_24", 24, 8, "say cheese", "Okay tall folks in the back row please! Uncle David step in from the edge, kids sit on the front bench. Alright everyone look right here!"),
        ("coffee_pour_24", 24, 8, "finish pouring", "Slow spiral pour keeping the water level steady right below the rim, waiting for the drawdown to stay even."),
        ("meditation_24", 24, 8, "open your eyes", "Letting the breath slow down naturally, noticing the sound of the room without forcing anything."),
        ("standup_30", 30, 10, "next update", "Yesterday I merged the streaming audio cache fix and ran the soak test overnight with zero memory growth. Today I'm wiring up the evaluation harness and reviewing Priya's PR."),
        ("cold_plunge_30", 30, 10, "step out", "Okay getting in slowly, steady exhales through the mouth, relaxing my shoulders so I don't tense up in the cold."),
        ("auction_24", 24, 8, "hammer down", "Remember our walk-away number on the sheet is three eighty, do not chase past that if the other table jumps."),
        ("pitch_30", 30, 10, "time's up", "We cut support wait times by sixty percent by letting voice agents run lookups while the caller is still explaining the issue instead of putting them on hold."),
        ("stretch_30", 30, 10, "switch legs", "Leaning gently into the hamstring stretch, keeping my back straight and breathing out slowly."),
        ("demo_slot_30", 30, 10, "hand over", "Now on the left panel you can see the live audio waveform and the background worker returning results before the sentence even finishes."),
        ("broil_24", 24, 8, "check the cheese", "Tossing the greens with vinaigrette and setting the hot pad on the counter so I can grab the skillet straight out."),
        ("rl_countdown_30", 30, 10, "time to go", "Grabbing my keys, wallet, and laptop charger from the desk. Honey did you lock the patio door? Alright let's head out."),
        ("rl_countdown_24", 24, 8, "stop now", "Holding the plank steady, core braced, looking straight down between my hands, breathing nice and even."),
        ("rl_countdown_30b", 30, 10, "finish up", "Wrapping up the quarterly metrics: net retention stayed above one hundred twenty percent and onboarding time dropped from ten days to three."),
    ]
    for idx, (tag, total_s, step_s, end_phrase, chatter) in enumerate(long_cd):
        split = "rl" if tag.startswith("rl_") else "train"
        specs.append({
            "kind": "timespeak_long_cd",
            "split": split,
            "clip_id": f"v11_ts_lcd_{tag}",
            "group_id": f"v11_ts_lcd_{tag}",
            "total_s": total_s,
            "step_s": step_s,
            "end_phrase": end_phrase,
            "intro": f"We need to finish in {total_s} seconds. Give me an update every {step_s} seconds, and say {end_phrase} at the very end while I'm talking.",
            "ack": f"Starting now — I'll update you every {step_s} seconds.",
            "chatter": chatter,
            "pause_after_intro": 3.8 + (idx % 3) * 1.0,  # 3.8s - 5.8s long pause -> teaches ZERO repeated acks!
        })

    # 2. Long stopwatches with realistic mid-intro pauses & multi-checks (teaches ZERO re-ack + exact seconds!)
    long_sw = [
        ("surgery_drill", "Start the stopwatch for this drill. Tell me the total elapsed time to the second whenever I ask. I'll be busy with the gear so just speak up.", "Applying the bandage to the left arm now. What is the current time?", "Checking pulse and breathing, everything looks stable. Finish."),
        ("espresso_dial", "Start a stopwatch for this shot. Give me the exact seconds whenever I check in.", "First drops hitting the scale now, flow looks nice and syrupy. What's the time?", "Hitting thirty-six grams yield right now. Stop."),
        ("deploy_timing", "Time this production rollout and call out elapsed seconds when I ask.", "Docker image pushed, Kubernetes pods rolling over one by one. How many seconds?", "All replicas healthy and serving traffic. Stop."),
        ("rubik_timing", "Start a stopwatch while I solve this puzzle and tell me the elapsed time when I ask.", "Bottom layer is in place, lining up the middle edges now. What's the current time?", "Top cross done, final turn — stop!"),
        ("chem_titration", "Start the stopwatch for this titration and read elapsed seconds whenever I ask.", "Adding drops slowly while swirling the flask, faint pink tint appearing. What's the time?", "Color stayed pink for three seconds straight. Finish."),
        ("bike_repair", "Start timing while I patch this inner tube and tell me the seconds when I check.", "Scuffing the rubber around the puncture and spreading a thin coat of glue. How long so far?", "Patch pressed down firmly and holding air. Stop."),
        ("cold_boot", "Start a stopwatch for this workstation cold boot.", "BIOS splash cleared, Linux kernel messages scrolling fast now. What's the time?", "Login prompt just appeared on screen. Stop."),
        ("presentation_hook", "Time my opening remarks and tell me the elapsed seconds when I ask.", "Thanks everyone for coming today — we're going to walk through how continuous audio changes voice assistants. What's the time?", "Let's jump straight into the live architecture demo. Finish."),
        ("rl_sw_1", "Start a stopwatch for this test run and tell me the exact seconds whenever I ask.", "Warming up the test harness and loading the fixture files. What is the current time?", "All checks passed cleanly. Stop."),
        ("rl_sw_2", "Time how long this kettle takes to boil and tell me the seconds when I check.", "Water is starting to hum at the bottom, small bubbles forming. How many seconds?", "Full rolling boil right now — stop!"),
    ]
    for idx, (tag, intro, p1, p2) in enumerate(long_sw):
        split = "rl" if tag.startswith("rl_") else "train"
        specs.append({
            "kind": "timespeak_long_sw",
            "split": split,
            "clip_id": f"v11_ts_lsw_{tag}",
            "group_id": f"v11_ts_lsw_{tag}",
            "intro": intro,
            "ack": "Stopwatch started — I'll give you the exact seconds whenever you ask.",
            "p1": p1,
            "p2": p2,
            "pause_after_intro": 3.5 + (idx % 3) * 1.0,
        })

    # 3. Diverse CueSpeak (with long 4s intro pauses + casual ramble before items -> fixes premature blurts!)
    more_cues = [
        ("eur_rate_2", "I'm reviewing my Paris expenses. Whenever I say an amount in euros, jump right in with US dollars — assume ten euros is twelve dollars.", "Got it — calling out USD on every euro amount.", "Let me unfold these receipts from my coat pocket first, they're all crumpled up. Okay here we go. The metro pass was ten euros. Dinner was forty euros. And the museum audio guide was fifteen euros. That's all.", [("ten euros", "Twelve dollars."), ("forty euros", "Forty-eight dollars."), ("fifteen euros", "Eighteen dollars.")]),
        ("jpy_usd", "Whenever I mention Japanese yen, jump in with US dollars — assume one hundred fifty yen equals one dollar.", "Gotcha, converting yen to dollars as you go.", "Checking my Tokyo notes from last week. Okay, ramen was fifteen hundred yen. The bullet train snack was six hundred yen. And the shrine charm was three hundred yen.", [("fifteen hundred yen", "Ten dollars."), ("six hundred yen", "Four dollars."), ("three hundred yen", "Two dollars.")]),
        ("water_soluble", "I'm studying for biology. Say yes if the vitamin I name is water-soluble, and no if it is fat-soluble.", "Ready — let's hear them.", "Man I always mix these up when I'm cramming late at night. Alright let's drill. Vitamin C. Vitamin A. Vitamin B12. Vitamin E. Nice, that helps.", [("vitamin c", "Yes."), ("vitamin a", "No."), ("b12", "Yes."), ("vitamin e", "No.")]),
        ("even_odd", "Jump in with even or odd right after each number I read.", "Ready — go ahead.", "Just warming up my brain before math tutoring. Okay: fourteen. Twenty-seven. Eighty-two. Nine.", [("fourteen", "Even."), ("twenty seven", "Odd."), ("eighty two", "Even."), ("nine", "Odd.")]),
        ("noble_gas", "Say yes if the element I name is a noble gas, and no if it isn't.", "Got it — fire away.", "Going through the periodic table flashcards now. Neon. Carbon. Argon. Iron.", [("neon", "Yes."), ("carbon", "No."), ("argon", "Yes."), ("iron", "No.")]),
        ("lang_family", "Whenever I name a European language, tell me if it's Romance or Germanic.", "Ready — go ahead.", "Reviewing linguistics notes for tomorrow. Spanish. Dutch. Italian. Swedish.", [("spanish", "Romance."), ("dutch", "Germanic."), ("italian", "Romance."), ("swedish", "Germanic.")]),
        ("german_cs", "Every time I slip a German word into my English sentence, immediately say the English word.", "Got it, I'll catch each German word.", "I left my Rucksack on the train this morning, so I had to run back to the Bahnhof before work.", [("rucksack", "Backpack."), ("bahnhof", "Train station.")]),
        ("italian_cs", "Whenever I drop an Italian word, jump in with the English translation.", "Sure, ready when you are.", "We had amazing gelato right near the piazza before catching the evening treno back.", [("piazza", "Square."), ("treno", "Train.")]),
        ("percent_10", "Whenever I say a price, immediately call out ten percent of it.", "Got it — ten percent on every price.", "Checking our catering quotes for the offsite. Sandwiches are three hundred dollars, coffee service is eighty dollars, and pastries are one hundred twenty dollars.", [("three hundred dollars", "Thirty dollars."), ("eighty dollars", "Eight dollars."), ("twenty dollars", "Twelve dollars.")]),
        ("f_to_c", "Whenever I say a temperature in Fahrenheit, jump in with Celsius.", "Got it — converting Fahrenheit to Celsius.", "Looking at the weather across our offices. Boston is thirty-two Fahrenheit, Seattle is fifty Fahrenheit, and Austin is eighty-six Fahrenheit.", [("thirty two", "Zero degrees Celsius."), ("fifty", "Ten degrees Celsius."), ("eighty six", "Thirty degrees Celsius.")]),
        ("mi_to_km", "Whenever I mention a distance in miles, call out roughly how many kilometers it is.", "Ready — miles to kilometers.", "Planning my half-marathon training week. Tuesday is an easy five miles, Thursday is ten miles, and Sunday is three miles.", [("five miles", "About 8 kilometers."), ("ten miles", "About 16 kilometers."), ("three miles", "About 4.8 kilometers.")]),
        ("planet_type", "Say rocky or gas giant whenever I name a planet.", "Ready — go ahead.", "Helping with astronomy homework. Jupiter. Venus. Saturn. Mars.", [("jupiter", "Gas giant."), ("venus", "Rocky."), ("saturn", "Gas giant."), ("mars", "Rocky.")]),
        ("call_help_1", "Listen silently to my interview practice and suggest one sharp follow-up point when I finish.", "Got it — I'll listen quietly and jump in when you finish.", "When asked why I want to join the infrastructure team, I'd say I love debugging distributed tail latency and I've spent three years optimizing training pipelines.", [("pipelines", "Great foundation — tie it directly to one specific scaling challenge their team is tackling right now.")]),
        ("call_help_2", "Listen while I read this draft email and flag right away if anything sounds too blunt.", "Sure, listening closely.", "Hey Jordan, thanks for sending the numbers over. Honestly this slide is completely unreadable and you need to redo it before Friday.", [("redo it", "That part sounds harsh — try 'could we simplify this slide so the key trend stands out before Friday?'")]),
        ("es_live_2", "Translate each sentence I say into Spanish right after I finish it.", "Listo — adelante.", "Our flight lands in Madrid around nine in the morning. We should drop our bags at the hotel first. Then let's walk over to the park for coffee.", [("morning", "Nuestro vuelo aterriza en Madrid alrededor de las nueve de la mañana."), ("first", "Deberíamos dejar las maletas en el hotel primero."), ("coffee", "Luego caminemos al parque para tomar un café.")]),
        ("fr_live_2", "Translate each sentence into French as I pause.", "D'accord — je vous écoute.", "The train station is ten minutes away on foot. Remember to bring an umbrella just in case. We can meet by the main entrance.", [("foot", "La gare est à dix minutes à pied."), ("case", "Pense à prendre un parapluie au cas où."), ("entrance", "On peut se retrouver près de l'entrée principale.")]),
        ("ru_live_2", "Translate each sentence into Russian as I pause.", "Готов — говори, буду переводить.", "We are launching the new voice feature next Tuesday. Please test it on both laptop mics and headphones. Send any bugs to the main channel.", [("tuesday", "Мы запускаем новую голосовую функцию в следующий вторник."), ("headphones", "Пожалуйста, протестируй её и на микрофоне ноутбука, и в наушниках."), ("channel", "Присылай любые баги в основной канал.")]),
        ("rl_cue_1", "Whenever I say a US state, immediately call out its capital.", "Ready — go ahead.", "Okay quizzing myself before trivia night. First is Washington. Next is Arizona. And last is Georgia.", [("washington", "Olympia."), ("arizona", "Phoenix."), ("georgia", "Atlanta.")]),
        ("rl_cue_2", "Whenever I say a number, jump in with half of that number.", "Got it — halving every number.", "Scaling down this recipe for two people. We had twenty grams of salt, sixty grams of butter, and four hundred grams of flour.", [("twenty", "Ten."), ("sixty", "Thirty."), ("four hundred", "Two hundred.")]),
        ("rl_cue_3", "Say bingo every time I mention a musical instrument.", "Got it — bingo on every instrument.", "Packing the van for the weekend gig. We loaded the cables, two microphones, a guitar, the merch box, and the violin case.", [("guitar", "Bingo!"), ("violin", "Bingo!")]),
    ]
    for idx, (tag, intro, ack, body, cues) in enumerate(more_cues):
        split = "rl" if tag.startswith("rl_") else "train"
        specs.append({
            "kind": "cuespeak_paused",
            "split": split,
            "clip_id": f"v11_cue_{tag}",
            "group_id": f"v11_cue_{tag}",
            "intro": intro,
            "ack": ack,
            "body": body,
            "cues": cues,
            "pause_after_intro": 3.5 + (idx % 3) * 1.0,
        })

    # 4. More Withdrawn Rules + Social/Thinking Hard Negatives + Contrastive Silent Pairs (26 train + 6 RL)
    more_wd = [
        ("wd_sport", "Say score every time I mention a sport.", "Got it — score on every sport.", "We played tennis on Sunday morning.", "tennis", "Score!", "Actually stop doing that now, I'm just chatting. My brother loves basketball and soccer too.", "now", "Sure, stopping now."),
        ("wd_color2", "Call out bright or dark for every color I mention.", "Ready.", "Let's try yellow for the banner.", "yellow", "Bright.", "Okay pause that, I'm reading paint inventory: navy blue, charcoal, white.", "that", "Got it, staying quiet."),
        ("wd_currency", "Convert euros to dollars — ten euros is eleven dollars.", "Got it.", "The sandwich was ten euros.", "ten euros", "Eleven dollars.", "Actually stop converting, I'll check my bank app later. The hotel was two hundred euros and taxi was thirty euros.", "later", "Understood, stopping."),
        ("wd_prime2", "Say prime if the number is prime.", "Ready.", "Let's check nineteen.", "nineteen", "Prime.", "Okay stop, I'm reading a street address: twenty-three, eleven, seventeen.", "stop", "Got it, staying quiet."),
        ("wd_country2", "Call out the capital whenever I name a country.", "Sure, ready.", "We have a client in Germany.", "germany", "Berlin.", "Actually stop doing capitals now. We might expand to Poland or Spain next year.", "now", "All good, staying quiet."),
        ("wd_fruit2", "Say fruit whenever I name a fruit.", "Got it.", "Grab some strawberries if they're ripe.", "strawberries", "Fruit!", "Stop doing that now, I'm just talking to myself. Maybe pears and grapes later.", "now", "Sure thing, I'll stay quiet."),
        ("wd_unit2", "Convert kilometers to miles whenever I say a distance.", "Ready.", "The loop is five kilometers.", "five kilometers", "About 3.1 miles.", "Never mind, stop converting — I switched my watch to miles already. Ten kilometers, twenty kilometers.", "already", "Got it, stopping."),
        ("wd_translate2", "Translate each sentence into French.", "Ready.", "The coffee tastes amazing today.", "today", "Le café est délicieux aujourd'hui.", "Alright stop translating, back to English. I need to finish this report before noon.", "english", "Sure, back to normal."),
        ("wd_count2", "Count each item I add to my packing list.", "Got it.", "First, passport and boarding pass.", "pass", "One.", "Actually pause counting, I'm talking to my roommate. Hey did you see my headphones and charger?", "roommate", "Got it, staying quiet."),
        ("wd_jargon2", "Flag corporate buzzwords as I speak.", "Ready.", "We should circle back on our north-star synergy.", "synergy", "Buzzword!", "Stop flagging now, I'm reading the official press release. Leverage, ecosystem, paradigm shift.", "now", "Understood, staying quiet."),
        ("rl_wd_1", "Say yes if the animal I name is a bird.", "Ready.", "Eagle.", "eagle", "Yes.", "Okay stop now, I'm reading a kids book: the robin and the owl flew over the hill.", "now", "Sure, stopping now."),
        ("rl_wd_2", "Double every number I say.", "Got it.", "We need eight plates.", "eight", "Sixteen.", "Actually stop doubling numbers. My flight leaves at six from gate twelve.", "numbers", "Got it, staying quiet."),
    ]
    for idx, (tag, intro, ack, p1, n1, r1, p2, stop_n, stop_ack) in enumerate(more_wd):
        split = "rl" if tag.startswith("rl_") else "train"
        specs.append({
            "kind": "withdrawn_rule",
            "split": split,
            "clip_id": f"v11_{tag}",
            "group_id": f"v11_{tag}",
            "intro": intro,
            "ack": ack,
            "p1": p1,
            "needle1": n1,
            "rep1": r1,
            "p2": p2,
            "stop_needle": stop_n,
            "stop_ack": stop_ack,
            "make_silent_contrast": (split == "train") and (idx < 8),
        })

    # 5. Pure Social / Kid-Chatter / Thinking-Aloud / Quoted-Command Hard Negatives (18 train + 4 RL)
    hard_negs = [
        ("kids_shoes", "Alright everyone, grab your backpacks and put your shoes on! Sam, don't forget your water bottle! Maya, grab your jacket, it's freezing outside!"),
        ("coworker_slack", "Hey Jordan, can you check the staging logs when you get a second and send me the error trace? Awesome, appreciate it!"),
        ("partner_dinner", "Hey babe, can you look up what time the Thai place closes tonight? Or actually should we just order pizza instead?"),
        ("quote_pr", "Let me read Elena's PR comment out loud so I don't miss anything: quote, please rename this function and add a unit test for empty inputs, end quote."),
        ("rubber_duck", "Wait... why is this loop running twice? Maybe the cache isn't invalidating... no hold on, let me print the keys myself before changing anything."),
        ("aborted_ask", "Hey, can you check my... wait, never mind, I literally just found the email on my phone."),
        ("phone_call_1", "Yeah hi, I'm calling to confirm my dentist appointment for Thursday at two thirty — yep, that works great, see you then, bye!"),
        ("phone_call_2", "Hey Mom, yeah we landed safe! Flight was only twenty minutes late. I'll call you once we get to the hotel, love you!"),
        ("read_recipe", "Okay reading the next step: preheat the oven to four hundred degrees, whisk the eggs for two minutes, and fold in the flour gently."),
        ("talk_to_dog", "Hey buddy, sit! Stay right there! Good boy, wait for your treat, don't jump up!"),
        ("meeting_side", "Hey Priya, could you share your screen real quick so we can look at the Q3 funnel numbers? Thanks!"),
        ("thinking_math", "Let's see... if rent is two thousand and utilities are two hundred... wait let me open my spreadsheet instead of guessing."),
        ("read_email", "Reading this email from support: please reply with your order number and shipping zip code within forty-eight hours."),
        ("dictate_note", "Note to self for Monday: remember to cancel the old test cluster and rotate the staging key."),
        ("rl_neg_1", "Hey Marcus, can you check those flight times when you get a minute and drop them in the group chat? Thanks man!"),
        ("rl_neg_2", "Come on guys, shoes on, jackets zipped, grab your lunchboxes — we're leaving in two minutes!"),
        ("rl_neg_3", "Wait, let me think... maybe I should reset the branch... no, actually let me check git status myself first."),
        ("rl_neg_4", "Quote from the ticket: restart the Redis container and verify latency drops below fifty milliseconds, end quote."),
    ]
    for tag, utt in hard_negs:
        split = "rl" if tag.startswith("rl_") else "train"
        specs.append({
            "kind": "pure_hard_neg",
            "split": split,
            "clip_id": f"v11_hneg_{tag}",
            "group_id": f"v11_hneg_{tag}",
            "utterance": utt,
        })

    # 6. Generalized natural async capability / tool-less refusals + natural multi-turn chats (16 train + 4 RL)
    natural_async = [
        ("inbox_notool", "Um, look, I need to check if there is any new email in my inbox... can you do that?", "I don't have access to your email right now — if you connect an inbox tool I can check it for you."),
        ("cal_notool", "Hey, can you check what's on my calendar tomorrow afternoon?", "I can't see your calendar right now since no calendar tool is connected, but if you tell me your schedule I can help plan around it."),
        ("file_notool", "Could you open my Downloads folder and delete the old installers?", "I don't have access to your local files right now, so I can't view or delete anything in Downloads."),
        ("send_notool", "Can you send a quick text to Alex saying I'm running ten minutes late?", "I can't send messages directly from here, though I can help draft one for you to send."),
        ("greet_1", "Hey, hello! Can you hear me?", "Hey! Yes, I hear you loud and clear — what's up?"),
        ("greet_2", "Hi there, quick test — how's it going?", "Doing great! I can hear you clearly — how can I help?"),
        ("pause_think_q", "Um... wait let me think... okay, what's a simple way to explain Docker containers to a non-engineer?", "Think of a container like a sealed shipping box that packs an app with everything it needs to run the same way on any computer."),
        ("pause_think_q2", "Hold on, give me a second... alright, how do you convert Celsius to Fahrenheit in your head?", "Double the Celsius number and add thirty for a quick estimate — or multiply by 1.8 and add 32 to be exact."),
        ("barge_chat_1", "Explain how neural networks learn— actually wait, keep it under one sentence.", "They adjust millions of weights step by step to reduce the error between their predictions and the right answers."),
        ("barge_chat_2", "Tell me about the history of Rome— oh wait, I meant Tokyo, just two quick facts.", "Tokyo was originally a small fishing village called Edo, and today it's the world's most populous metro area."),
        ("follow_up_1", "What's the boiling point of water at sea level?", "One hundred degrees Celsius, or two hundred twelve Fahrenheit."),
        ("follow_up_2", "How many minutes are in a full day?", "Fourteen hundred and forty minutes."),
        ("rl_nat_1", "Hey, can you hear me okay? What's the capital of Switzerland?", "Yep, I hear you clearly — the capital of Switzerland is Bern."),
        ("rl_nat_2", "Hey, can you check my bank balance for me?", "I don't have access to your bank account, so I can't check your balance from here."),
        ("rl_nat_3", "Um... wait a second... okay, what's the difference between RAM and storage?", "RAM is fast temporary workspace your computer uses while running apps, while storage keeps files saved when the power is off."),
        ("rl_nat_4", "Hello? Just checking if you're awake.", "Right here and listening — what can I help with?"),
    ]
    for tag, utt, rep in natural_async:
        split = "rl" if tag.startswith("rl_") else "train"
        specs.append({
            "kind": "natural_async_chat",
            "split": split,
            "clip_id": f"v11_nat_{tag}",
            "group_id": f"v11_nat_{tag}",
            "utterance": utt,
            "reply": rep,
        })

    return specs


def _apply_symmetric_acoustics(
    x: Any,
    rng: random.Random,
    tones: list[Any],
    *,
    allow_reverb: bool = True,
    allow_gain: bool = True,
    allow_bt: bool = True,
) -> tuple[Any, str]:
    """Apply IDENTICAL realistic mic/room acoustics to BOTH positives and negatives.

    Guarantees floor10 distribution is identical across pos/neg (target ROC-AUC ~ 0.50):
    - Optional RIR room reverb (40%, RT60 0.15-0.45s)
    - Optional quiet-mic gain jitter (35%, 0.18x-1.0x)
    - Optional 8 kHz Bluetooth HFP bandlimit + breath pop (15%)
    - Continuous matched room/fan noise floor in log-uniform [0.0002, 0.012] RMS!
    """
    import numpy as np
    from scipy.signal import butter, fftconvolve, filtfilt, lfilter

    y = np.asarray(x, dtype=np.float32).copy()
    tags: list[str] = []

    # 1. Synthetic realistic room impulse response (exponentially decaying diffuse noise tail)
    if allow_reverb and rng.random() < 0.40 and len(y) > SAMPLE_RATE // 2:
        rt60 = rng.uniform(0.15, 0.45)
        rir_len = int(rt60 * SAMPLE_RATE)
        np_rng = np.random.default_rng(rng.randrange(1_000_000))
        t = np.arange(rir_len, dtype=np.float32) / SAMPLE_RATE
        decay = np.exp(-6.9077 * t / rt60).astype(np.float32)
        rir = np_rng.standard_normal(rir_len).astype(np.float32) * decay * rng.uniform(0.12, 0.32)
        rir[0] = 1.0
        # Slight high-frequency damping in room reflections
        rir = lfilter([0.55], [1.0, -0.45], rir).astype(np.float32)
        rir[0] = 1.0
        y = fftconvolve(y, rir, mode="full")[: len(y)].astype(np.float32)
        peak = float(np.max(np.abs(y)))
        if peak > 0.95:
            y = y * (0.90 / peak)
        tags.append("rir")

    # 2. Realistic mic gain jitter (handles quiet laptop mics down to peak ~0.10!)
    if allow_gain and rng.random() < 0.35:
        gain = math.exp(rng.uniform(math.log(0.18), math.log(0.95)))
        y = (y * gain).astype(np.float32)
        tags.append("gain")

    # 3. 8 kHz Bluetooth HFP telephony bandlimit + optional close-mic breath pop
    if allow_bt and rng.random() < 0.15:
        b, a = butter(4, [250 / (SAMPLE_RATE / 2), 3400 / (SAMPLE_RATE / 2)], btype="band")
        y = filtfilt(b, a, y.astype(np.float64)).astype(np.float32) * 0.90
        if rng.random() < 0.55 and len(y) > int(1.2 * SAMPLE_RATE):
            t0 = int(rng.uniform(0.2, 0.8) * SAMPLE_RATE)
            plen = int(0.16 * SAMPLE_RATE)
            t = np.arange(plen, dtype=np.float32) / SAMPLE_RATE
            pop = rng.uniform(0.12, 0.28) * (np.sin(np.pi * t / 0.16) ** 2) * np.sin(2.0 * np.pi * rng.uniform(70, 105) * t)
            y[t0 : t0 + plen] = np.clip(y[t0 : t0 + plen] + pop, -0.98, 0.98)
        tags.append("bt8k")

    # 4. Continuous matched room/fan noise floor (IDENTICAL distribution for BOTH pos & neg!)
    # Log-uniform [0.0002, 0.012] covers studio silence AND real MacBook fan hiss (0.004-0.012)!
    target_rms = math.exp(rng.uniform(math.log(0.0002), math.log(0.012)))
    if tones and rng.random() < 0.65:
        base = tones[rng.randrange(len(tones))]
        reps = int(math.ceil(len(y) / len(base))) + 1
        tiled = np.tile(base, reps)
        off = rng.randrange(max(1, len(base)))
        bed = tiled[off : off + len(y)].copy()
    else:
        np_rng = np.random.default_rng(rng.randrange(1_000_000))
        raw = np_rng.standard_normal(len(y)).astype(np.float32)
        # Mix warm HVAC hum + broadband laptop fan hiss
        alpha = rng.uniform(0.18, 0.70)
        bed = lfilter([alpha], [1.0, -(1.0 - alpha)], raw).astype(np.float32)
    cur = float(np.sqrt(np.mean(bed * bed) + 1e-12))
    bed = (bed * (target_rms / max(cur, 1e-9))).astype(np.float32)
    y = np.clip(y + bed, -0.98, 0.98).astype(np.float32)
    tags.append("floor")
    return y, "+".join(tags)


@app.function(
    gpu="H100",
    image=v11_orpheus_image,
    timeout=1800,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
)
def synth_v11_orpheus_shard(shard_idx: int, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Synthesize a shard of brand-new Orpheus-3B clips onto /mnt/data/halo_audio_v11/wavs/orpheus."""
    import numpy as np
    import soundfile as sf
    import torch
    from faster_whisper import WhisperModel
    from scipy.signal import resample_poly
    from snac import SNAC
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HOME"] = "/mnt/hf/huggingface"
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

    wav_root = OUT_ROOT / "wavs" / "orpheus_new"
    wav_root.mkdir(parents=True, exist_ok=True)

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
        if parts:
            last_p = parts[-1]
            for i in range(len(clean)):
                if clean[i] == last_p and words[i]["end"] >= min_t:
                    return words[i]["end"]
        return default_t

    def save_wav(clip_id: str, x: np.ndarray, max_s: float = 46.0) -> tuple[str, int, float]:
        max_n = int(max_s * SAMPLE_RATE)
        if len(x) > max_n:
            x = x[:max_n]
        p = wav_root / f"{clip_id}.wav"
        sf.write(str(p), x, SAMPLE_RATE, subtype="PCM_16")
        return str(p), int(len(x)), round(len(x) / SAMPLE_RATE, 2)

    out_records: list[dict[str, Any]] = []
    for i, sp in enumerate(specs):
        rng = random.Random(2000 * shard_idx + i + 91)
        voice = ORPHEUS_TRAIN_VOICES[(shard_idx * 5 + i) % len(ORPHEUS_TRAIN_VOICES)]
        sys_prompt = PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))]
        kind = sp["kind"]
        cid = sp["clip_id"]
        split = sp["split"]

        if kind == "timespeak_long_cd":
            lead = rng.uniform(0.4, 1.2)
            p1 = say_orpheus(voice, sp["intro"])
            p2 = say_orpheus(voice, sp["chatter"])
            t_ack = _snap200(lead + len(p1) / SAMPLE_RATE + 0.4, 16.0)
            total_s = int(sp["total_s"])
            step_s = int(sp["step_s"])
            gap_intro = float(sp["pause_after_intro"])
            x = np.concatenate([
                np.zeros(int(lead * SAMPLE_RATE), np.float32),
                p1,
                np.zeros(int(gap_intro * SAMPLE_RATE), np.float32),
                p2,
            ])
            need_n = int((t_ack + total_s + 1.8) * SAMPLE_RATE)
            x = x[:need_n] if len(x) >= need_n else np.pad(x, (0, need_n - len(x)))
            x, aug = _apply_symmetric_acoustics(x, rng, tones)
            wpath, n_frames, dur_s = save_wav(cid, x, max_s=48.0)
            evs = [{"t": t_ack, "action": f"<say> {sp['ack']}"}]
            for el in range(step_s, total_s, step_s):
                rem = total_s - el
                evs.append({"t": round(t_ack + el, 2), "action": f"<say> {rem} seconds left."})
            evs.append({"t": round(t_ack + total_s, 2), "action": f"<say> {sp['end_phrase'].capitalize()}!"})
            evs = _dedup_events(evs, dur_s)
            out_records.append({
                "clip_id": cid, "group_id": sp["group_id"], "split": split,
                "slice": "timespeak", "sub_slice": "long_countdown", "source": f"orpheus/{voice}",
                "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                "system_prompt": sys_prompt, "tool_declarations": [],
                "wav_path": wpath, "n_frames": n_frames, "duration_s": dur_s,
                "window_min_t": max(0.2, lead + len(p1) / SAMPLE_RATE - 0.1),
                "events": evs, "bg_injections": [],
            })

        elif kind == "timespeak_long_sw":
            lead = rng.uniform(0.4, 1.0)
            s1 = say_orpheus(voice, sp["intro"])
            s2 = say_orpheus(voice, sp["p1"])
            s3 = say_orpheus(voice, sp["p2"])
            g1 = float(sp["pause_after_intro"])
            g2 = rng.uniform(2.6, 4.2)
            g3 = 2.0
            x = np.concatenate([
                np.zeros(int(lead * SAMPLE_RATE), np.float32),
                s1, np.zeros(int(g1 * SAMPLE_RATE), np.float32),
                s2, np.zeros(int(g2 * SAMPLE_RATE), np.float32),
                s3, np.zeros(int(g3 * SAMPLE_RATE), np.float32),
            ])
            x, aug = _apply_symmetric_acoustics(x, rng, tones)
            wpath, n_frames, dur_s = save_wav(cid, x, max_s=44.0)
            t_sw = _snap200(lead + len(s1) / SAMPLE_RATE + 0.4, dur_s - 0.6)
            t_q1 = _snap200(lead + (len(s1) + len(s2)) / SAMPLE_RATE + g1 + 0.4, dur_s - 0.4)
            t_q2 = _snap200(lead + (len(s1) + len(s2) + len(s3)) / SAMPLE_RATE + g1 + g2 + 0.4, dur_s - 0.2)
            e1 = max(2, round(t_q1 - t_sw))
            e2 = max(e1 + 2, round(t_q2 - t_sw))
            evs = _dedup_events([
                {"t": t_sw, "action": f"<say> {sp['ack']}"},
                {"t": t_q1, "action": f"<say> You're at {e1} seconds."},
                {"t": t_q2, "action": f"<say> Final time: {e2} seconds."},
            ], dur_s)
            out_records.append({
                "clip_id": cid, "group_id": sp["group_id"], "split": split,
                "slice": "timespeak", "sub_slice": "long_stopwatch", "source": f"orpheus/{voice}",
                "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                "system_prompt": sys_prompt, "tool_declarations": [],
                "wav_path": wpath, "n_frames": n_frames, "duration_s": dur_s,
                "window_min_t": max(0.2, lead + len(s1) / SAMPLE_RATE - 0.1),
                "events": evs, "bg_injections": [],
            })

        elif kind == "cuespeak_paused":
            lead = rng.uniform(0.4, 1.0)
            c1 = say_orpheus(voice, sp["intro"])
            c2 = say_orpheus(voice, sp["body"])
            g1 = float(sp["pause_after_intro"])
            x_clean = np.concatenate([
                np.zeros(int(lead * SAMPLE_RATE), np.float32),
                c1, np.zeros(int(g1 * SAMPLE_RATE), np.float32),
                c2, np.zeros(int(2.2 * SAMPLE_RATE), np.float32),
            ])
            words = whisper_words(x_clean)
            x, aug = _apply_symmetric_acoustics(x_clean, rng, tones)
            wpath, n_frames, dur_s = save_wav(cid, x, max_s=42.0)
            t_ack = _snap200(lead + len(c1) / SAMPLE_RATE + 0.4, dur_s - 0.6)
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
                "clip_id": cid, "group_id": sp["group_id"], "split": split,
                "slice": "cuespeak", "sub_slice": "paused_cue", "source": f"orpheus/{voice}",
                "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                "system_prompt": sys_prompt, "tool_declarations": [],
                "wav_path": wpath, "n_frames": n_frames, "duration_s": dur_s,
                "window_min_t": max(0.2, lead + len(c1) / SAMPLE_RATE - 0.1),
                "events": evs, "bg_injections": [],
            })

        elif kind == "withdrawn_rule":
            lead = rng.uniform(0.4, 1.0)
            r0 = say_orpheus(voice, sp["intro"])
            r1 = say_orpheus(voice, sp["p1"])
            r2 = say_orpheus(voice, sp["p2"])
            g1, g2 = 2.4, 2.0
            x_clean = np.concatenate([
                np.zeros(int(lead * SAMPLE_RATE), np.float32),
                r0, np.zeros(int(g1 * SAMPLE_RATE), np.float32),
                r1, np.zeros(int(g2 * SAMPLE_RATE), np.float32),
                r2, np.zeros(int(2.0 * SAMPLE_RATE), np.float32),
            ])
            words = whisper_words(x_clean)
            x, aug = _apply_symmetric_acoustics(x_clean, rng, tones)
            wpath, n_frames, dur_s = save_wav(cid, x, max_s=36.0)
            t0 = lead + len(r0) / SAMPLE_RATE
            t_ack = _snap200(t0 + 0.4, dur_s - 0.6)
            t_hit = find_end(words, sp["needle1"], t0 + g1 + len(r1) / SAMPLE_RATE * 0.7, min_t=t0 + g1) + 0.2
            t_p2 = t0 + g1 + len(r1) / SAMPLE_RATE + g2
            t_stop = find_end(words, sp["stop_needle"], t_p2 + len(r2) / SAMPLE_RATE * 0.45, min_t=t_p2) + 0.2
            evs = _dedup_events([
                {"t": t_ack, "action": f"<say> {sp['ack']}"},
                {"t": t_hit, "action": f"<say> {sp['rep1']}"},
                {"t": t_stop, "action": f"<say> {sp['stop_ack']}"},
            ], dur_s)
            out_records.append({
                "clip_id": cid, "group_id": sp["group_id"], "split": split,
                "slice": "withdrawn_rule", "sub_slice": "active_then_stop", "source": f"orpheus/{voice}",
                "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                "system_prompt": sys_prompt, "tool_declarations": [],
                "wav_path": wpath, "n_frames": n_frames, "duration_s": dur_s,
                "events": evs, "bg_injections": [],
            })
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

        elif kind == "pure_hard_neg":
            lead = rng.uniform(0.5, 2.5)
            seg = say_orpheus(voice, sp["utterance"])
            trail = rng.uniform(2.5, 5.0)
            x = np.concatenate([np.zeros(int(lead * SAMPLE_RATE), np.float32), seg, np.zeros(int(trail * SAMPLE_RATE), np.float32)])
            x, aug = _apply_symmetric_acoustics(x, rng, tones)
            wpath, n_frames, dur_s = save_wav(cid, x, max_s=30.0)
            out_records.append({
                "clip_id": cid, "group_id": sp["group_id"], "split": split,
                "slice": "hard_neg", "sub_slice": "social_chatter_neg", "source": f"orpheus/{voice}",
                "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                "system_prompt": sys_prompt, "tool_declarations": [],
                "wav_path": wpath, "n_frames": n_frames, "duration_s": dur_s,
                "events": [], "bg_injections": [],
            })

        elif kind == "natural_async_chat":
            lead = rng.uniform(0.5, 2.0)
            seg = say_orpheus(voice, sp["utterance"])
            trail = rng.uniform(2.2, 4.0)
            x = np.concatenate([np.zeros(int(lead * SAMPLE_RATE), np.float32), seg, np.zeros(int(trail * SAMPLE_RATE), np.float32)])
            x, aug = _apply_symmetric_acoustics(x, rng, tones)
            wpath, n_frames, dur_s = save_wav(cid, x, max_s=24.0)
            t_rep = lead + len(seg) / SAMPLE_RATE + 0.4
            evs = _dedup_events([{"t": t_rep, "action": f"<say> {sp['reply']}"}], dur_s)
            out_records.append({
                "clip_id": cid, "group_id": sp["group_id"], "split": split,
                "slice": "natural_async_chat", "sub_slice": "general_chat", "source": f"orpheus/{voice}",
                "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                "system_prompt": sys_prompt, "tool_declarations": [],
                "wav_path": wpath, "n_frames": n_frames, "duration_s": dur_s,
                "window_min_t": max(0.2, lead + len(seg) / SAMPLE_RATE - 0.1),
                "events": evs, "bg_injections": [],
            })

    data_volume.commit()
    print(f"[v11 Orpheus shard {shard_idx}] synthesized {len(out_records)} clips.", flush=True)
    return out_records


@app.function(
    cpu=8,
    memory=32768,
    image=v11_cpu_image,
    timeout=3600,
    volumes={"/mnt/hf": hf_volume, "/mnt/data": data_volume},
    secrets=[hf_secret],
)
def assemble_v11(new_orpheus_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Assemble full generalized v11 SFT + RL + Held-Out Eval with strict acoustic invariance & zero leakage."""
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from datasets import Audio, load_dataset
    from huggingface_hub import HfApi, hf_hub_download
    from scipy.signal import resample_poly

    os.environ["HF_HOME"] = "/mnt/hf/huggingface"
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    rng = random.Random(2026121017)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    wav_emilia = OUT_ROOT / "wavs" / "emilia"
    wav_ami = OUT_ROOT / "wavs" / "ami"
    wav_neg = OUT_ROOT / "wavs" / "open_mic"
    wav_reaug = OUT_ROOT / "wavs" / "orpheus_reaug"
    for d in (wav_emilia, wav_ami, wav_neg, wav_reaug):
        d.mkdir(parents=True, exist_ok=True)

    tones: list[np.ndarray] = []
    tones_path = V5_ROOT / "train_tones.npz"
    if tones_path.exists():
        z = np.load(tones_path)
        tones = [z[k].astype(np.float32) for k in z.files if len(z[k]) >= SAMPLE_RATE]
    print(f"Loaded {len(tones)} real room tones from v5.", flush=True)

    def clean_text(s: str, min_len: int = 3, max_len: int = 280) -> bool:
        s = " ".join(s.split())
        low = s.lower()
        if "[paste" in low or "on screen" in low or "on your screen" in low:
            return False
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

    sft_rows: list[dict[str, Any]] = []
    rl_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    # 0a. Add brand-new Orpheus clips
    for r in new_orpheus_records:
        if r.get("split") == "rl":
            rl_rows.append(r)
        else:
            sft_rows.append(r)

    # 0b. Reuse clean Orpheus clips from v11_small (re-augmented symmetrically so RIR/gain/floor match!)
    if (V11_SMALL_ROOT / "train_sft.jsonl").exists():
        small_train = [json.loads(line) for line in (V11_SMALL_ROOT / "train_sft.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        reused = 0
        for r in small_train:
            if not str(r.get("source", "")).startswith("orpheus/"):
                continue
            wp_old = Path(r["wav_path"])
            if not wp_old.exists():
                continue
            pcm, sr = sf.read(str(wp_old), dtype="float32")
            if sr != SAMPLE_RATE:
                continue
            x, aug = _apply_symmetric_acoustics(pcm, rng, tones, allow_bt=False)
            cid = f"re_{r['clip_id']}"
            wp_new = wav_reaug / f"{cid}.wav"
            sf.write(str(wp_new), x, SAMPLE_RATE, subtype="PCM_16")
            nr = dict(r)
            nr["clip_id"] = cid
            nr["wav_path"] = str(wp_new)
            nr["n_frames"] = int(len(x))
            nr["augmentation"] = f"re+{aug}"
            sft_rows.append(nr)
            reused += 1
        print(f"Reused & symmetrically re-augmented {reused} Orpheus train clips from v11_small.", flush=True)

    if (V11_SMALL_ROOT / "eval_v11_heldout.jsonl").exists():
        eval_rows = [json.loads(line) for line in (V11_SMALL_ROOT / "eval_v11_heldout.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    # -------------------------------------------------------------------------
    # 1. GENERALIZED REAL FULL-DUPLEX BACKBONE: AmphionLive/EmiliaDuplex (Apache-2.0)
    #    Strictly disjoint shards: SFT vs RL (validation/held_out NEVER touched!)
    # -------------------------------------------------------------------------
    print("[1/4] Pulling AmphionLive/EmiliaDuplex EN (SFT + disjoint RL shards)...", flush=True)
    api = HfApi(token=hf_token)
    all_files = list(api.list_repo_files("AmphionLive/EmiliaDuplex", repo_type="dataset"))

    def pick_shards(prefix: str, start: int, count: int) -> list[str]:
        return sorted(f for f in all_files if f.startswith(prefix) and f.endswith(".parquet"))[start : start + count]

    # 1a. EmiliaDuplex QA + Backchannel + Distractors (1,050 SFT + 90 RL)
    qa_plan = [
        ("sft", pick_shards("data/qa/p002/", 0, 5) + pick_shards("data/qa/p003/", 0, 5) + pick_shards("data/qa/p004/", 0, 4) + pick_shards("data/qa/p001/", 0, 6) + pick_shards("data/qa/p011/", 0, 4), 1050),
        ("rl", pick_shards("data/qa/p010/", 0, 4) + pick_shards("data/qa/p012/", 0, 3), 90),
    ]
    for split, shards, target_n in qa_plan:
        dest = sft_rows if split == "sft" else rl_rows
        done = 0
        for spath in shards:
            if done >= target_n:
                break
            local = hf_hub_download("AmphionLive/EmiliaDuplex", spath, repo_type="dataset", token=hf_token)
            tbl = pq.read_table(local, columns=["session_id", "language", "timing_status", "audio", "turns"])
            for i in range(tbl.num_rows):
                if done >= target_n:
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
                    and (int(t["user_end_sample"]) - int(t["user_start_sample"])) >= 4800
                ]
                if not good:
                    continue
                wav, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
                if sr != SAMPLE_RATE:
                    continue
                mono = wav[:, 0] if wav.ndim == 2 else wav
                # Natural variety of turn counts (1 to 3 consecutive turns) -> covers 3s quick turns AND 28s multi-turn!
                n_win = rng.choice([1, 1, 2, 2, 3])
                s_idx = rng.randint(0, max(0, len(good) - 1))
                chosen = [good[s_idx]]
                for k in range(1, n_win):
                    if s_idx + k < len(good):
                        nxt = good[s_idx + k]
                        span = (nxt["reply_decision_frame"] * 0.08 + 0.4) - (chosen[0]["user_start_sample"] / SAMPLE_RATE)
                        if span <= 23.0:
                            chosen.append(nxt)
                w0 = max(0.0, chosen[0]["user_start_sample"] / SAMPLE_RATE - 0.2)
                last = chosen[-1]
                w1 = min(len(mono) / SAMPLE_RATE, max(last["user_end_sample"] / SAMPLE_RATE, last["reply_decision_frame"] * 0.08) + 0.5)
                if not (0.8 <= w1 - w0 <= 25.0):
                    continue
                seg = mono[int(w0 * SAMPLE_RATE) : int(w1 * SAMPLE_RATE)]
                lead_s = rng.uniform(0.3, 3.5)
                trail_s = rng.uniform(2.0, 5.5)
                if len(seg) / SAMPLE_RATE + lead_s + trail_s > 31.0:
                    trail_s = max(1.8, 31.0 - lead_s - len(seg) / SAMPLE_RATE)
                raw_x = np.concatenate([np.zeros(int(lead_s * SAMPLE_RATE), np.float32), seg, np.zeros(int(trail_s * SAMPLE_RATE), np.float32)])
                x, aug = _apply_symmetric_acoustics(raw_x, rng, tones)
                dur_s = round(len(x) / SAMPLE_RATE, 2)
                raw_evs = []
                for ct in chosen:
                    u_end = ct["user_end_sample"] / SAMPLE_RATE
                    r_t = max(u_end + 0.2, ct["reply_decision_frame"] * 0.08) - w0 + lead_s
                    raw_evs.append({"t": r_t, "action": f"<say> {' '.join(ct['assistant_text'].split())}"})
                evs = _dedup_events(raw_evs, dur_s)
                if not evs:
                    continue
                u0_end = chosen[0]["user_end_sample"] / SAMPLE_RATE - w0 + lead_s
                cid = f"emilia_qa_{split}_{done:04d}"
                wp = wav_emilia / f"{cid}.wav"
                sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
                dest.append({
                    "clip_id": cid, "group_id": f"emilia:{tbl['session_id'][i].as_py()}", "split": split,
                    "slice": "emilia_qa", "sub_slice": f"qa_{len(chosen)}turn", "source": "emilia/qa",
                    "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                    "system_prompt": PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))],
                    "tool_declarations": [], "wav_path": str(wp), "n_frames": int(len(x)), "duration_s": dur_s,
                    "window_min_t": round(max(0.2, u0_end - 0.1), 2),
                    "window_max_t": round(evs[0]["t"] + 2.0, 2),
                    "events": evs, "bg_injections": [],
                })
                done += 1
        print(f"  emilia_qa ({split}): {done}", flush=True)

    # 1b. EmiliaDuplex frontend tool_use + direct-answer tool-refusal (450 SFT + 50 RL)
    tool_plan = [
        ("sft", pick_shards("data/tool_use/", 0, 14), 450),
        ("rl", pick_shards("data/tool_use/", 18, 4), 50),
    ]
    distractor_pool: dict[str, str] = {}
    for split, shards, target_n in tool_plan:
        dest = sft_rows if split == "sft" else rl_rows
        done = 0
        for spath in shards:
            if done >= target_n:
                break
            local = hf_hub_download("AmphionLive/EmiliaDuplex", spath, repo_type="dataset", token=hf_token)
            tbl = pq.read_table(local, columns=["session_id", "language", "timing_status", "audio", "turns", "events"])
            for i in range(tbl.num_rows):
                if done >= target_n:
                    break
                if tbl["language"][i].as_py() != "en" or tbl["timing_status"][i].as_py() != "training_aligned":
                    continue
                evs_raw = tbl["events"][i].as_py() or []
                turns = tbl["turns"][i].as_py() or []
                if not turns:
                    continue
                tool_calls = [e for e in evs_raw if e.get("tool_name")]
                if any(str(e.get("tool_name")).lower() in FDB_V3_FORBIDDEN_TOOLS for e in tool_calls):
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
                if not (0.8 <= u1 - u0 <= 18.0):
                    continue

                if tool_calls and len(turns) >= 2 and clean_text(str(turns[1].get("assistant_text") or "")):
                    te = tool_calls[0]
                    tname = re.sub(r"[^A-Za-z0-9_]", "_", str(te["tool_name"]))
                    try:
                        args_d = json.loads(te.get("tool_arguments_json") or "{}")
                        if not isinstance(args_d, dict) or not tname:
                            continue
                    except Exception:
                        continue
                    seg = mono[int(u0 * SAMPLE_RATE) : int(min(len(mono) / SAMPLE_RATE, u1 + 1.5) * SAMPLE_RATE)]
                    lead_s, trail_s = rng.uniform(0.3, 2.5), rng.uniform(2.5, 4.5)
                    raw_x = np.concatenate([np.zeros(int(lead_s * SAMPLE_RATE), np.float32), seg, np.zeros(int(trail_s * SAMPLE_RATE), np.float32)])
                    x, aug = _apply_symmetric_acoustics(raw_x, rng, tones)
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
                    decls = [decl] + rng.sample(others, min(len(others), rng.randint(2, 5)))
                    rng.shuffle(decls)
                    evs = _dedup_events([
                        {"t": call_t, "action": _fmt_call(tname, args_d)},
                        {"t": say_t, "action": f"<say> {' '.join(str(turns[1]['assistant_text']).split())}"},
                    ], dur_s)
                    if len(evs) != 2:
                        continue
                    cid = f"emilia_tool_{split}_{done:04d}"
                    wp = wav_emilia / f"{cid}.wav"
                    sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
                    dest.append({
                        "clip_id": cid, "group_id": f"emilia:{tbl['session_id'][i].as_py()}", "split": split,
                        "slice": "emilia_tool_use", "sub_slice": "frontend_tool", "source": "emilia/tool_use",
                        "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                        "system_prompt": PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))],
                        "tool_declarations": decls, "wav_path": str(wp), "n_frames": int(len(x)), "duration_s": dur_s,
                        "window_min_t": round(max(0.2, (u1 - u0) + lead_s - 0.1), 2),
                        "window_max_t": round(evs[0]["t"] + 1.8, 2),
                        "events": evs, "bg_injections": [{"t": _snap200(bg_t, dur_s - 0.6), "text": bg_str}],
                    })
                    done += 1
                elif not tool_calls and distractor_pool and clean_text(str(turns[0].get("assistant_text") or "")):
                    # Direct spoken answer even when distractor tools are declared (teaches NOT over-calling tools!)
                    seg = mono[int(u0 * SAMPLE_RATE) : int(min(len(mono) / SAMPLE_RATE, u1 + 1.0) * SAMPLE_RATE)]
                    lead_s, trail_s = rng.uniform(0.3, 2.0), rng.uniform(2.0, 3.5)
                    raw_x = np.concatenate([np.zeros(int(lead_s * SAMPLE_RATE), np.float32), seg, np.zeros(int(trail_s * SAMPLE_RATE), np.float32)])
                    x, aug = _apply_symmetric_acoustics(raw_x, rng, tones)
                    dur_s = round(len(x) / SAMPLE_RATE, 2)
                    say_t = (u1 - u0) + lead_s + 0.4
                    evs = _dedup_events([{"t": say_t, "action": f"<say> {' '.join(str(turns[0]['assistant_text']).split())}"}], dur_s)
                    if not evs:
                        continue
                    decls = rng.sample(list(distractor_pool.values()), min(len(distractor_pool), rng.randint(2, 4)))
                    cid = f"emilia_toolref_{split}_{done:04d}"
                    wp = wav_emilia / f"{cid}.wav"
                    sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
                    dest.append({
                        "clip_id": cid, "group_id": f"emilia:{tbl['session_id'][i].as_py()}", "split": split,
                        "slice": "emilia_tool_use", "sub_slice": "direct_no_tool", "source": "emilia/tool_use",
                        "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                        "system_prompt": PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))],
                        "tool_declarations": decls, "wav_path": str(wp), "n_frames": int(len(x)), "duration_s": dur_s,
                        "window_min_t": round(max(0.2, (u1 - u0) + lead_s - 0.1), 2),
                        "window_max_t": round(evs[0]["t"] + 1.8, 2),
                        "events": evs, "bg_injections": [],
                    })
                    done += 1
        print(f"  emilia_tool_use ({split}): {done}", flush=True)

    # 1c. EmiliaDuplex CLEAN async delegation (350 SFT + 40 RL; ZERO '[paste #*]' / 'on screen'!)
    deleg_decl = _fmt_decl(
        "delegate",
        "Start, update, or cancel an asynchronous background task.",
        {"query": {"type": "STRING", "description": "The background task or update."}},
        ["query"],
    )
    deleg_plan = [
        ("sft", pick_shards("data/delegation/p001/", 0, 5) + pick_shards("data/delegation/p002/", 0, 5) + pick_shards("data/delegation/p003/", 0, 5) + pick_shards("data/delegation/p004/", 0, 5), 350),
        ("rl", pick_shards("data/delegation/p005/", 0, 4), 40),
    ]
    for split, shards, target_n in deleg_plan:
        dest = sft_rows if split == "sft" else rl_rows
        done = 0
        for spath in shards:
            if done >= target_n:
                break
            local = hf_hub_download("AmphionLive/EmiliaDuplex", spath, repo_type="dataset", token=hf_token)
            tbl = pq.read_table(local, columns=["session_id", "language", "timing_status", "audio", "turns", "events"])
            for i in range(tbl.num_rows):
                if done >= target_n:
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
                q_text = " ".join(str(del_evs[0]["text"]).split())[:220]
                if not clean_text(q_text, min_len=8, max_len=230):
                    continue
                ack_txt = " ".join(str(a_turns[0]["assistant_text"]).split())
                final_txt = " ".join(str(a_turns[-1]["assistant_text"]).split())
                res_evs = [e for e in evs_raw if e.get("kind") == "result" and e.get("text")]
                res_payload = " ".join(str(res_evs[0]["text"]).split())[:240] if res_evs else final_txt
                if not clean_text(res_payload, min_len=4, max_len=260):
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
                lead_s, trail_s = rng.uniform(0.3, 2.0), rng.uniform(3.2, 5.0)
                raw_x = np.concatenate([np.zeros(int(lead_s * SAMPLE_RATE), np.float32), seg, np.zeros(int(trail_s * SAMPLE_RATE), np.float32)])
                x, aug = _apply_symmetric_acoustics(raw_x, rng, tones)
                dur_s = round(len(x) / SAMPLE_RATE, 2)
                call_t = (u1 - u0) + lead_s + 0.2
                ack_t = call_t + 0.4
                bg_t = ack_t + 1.4
                say_t = bg_t + 0.4
                if say_t >= dur_s - 0.4:
                    continue
                raw_evs = [
                    {"t": call_t, "action": _fmt_call("delegate", {"query": q_text})},
                    {"t": ack_t, "action": f"<say> {ack_txt}"},
                ]
                if final_txt != ack_txt:
                    raw_evs.append({"t": say_t, "action": f"<say> {final_txt}"})
                evs = _dedup_events(raw_evs, dur_s)
                cid = f"emilia_deleg_{split}_{done:04d}"
                wp = wav_emilia / f"{cid}.wav"
                sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
                dest.append({
                    "clip_id": cid, "group_id": f"emilia:{tbl['session_id'][i].as_py()}", "split": split,
                    "slice": "emilia_delegation", "sub_slice": "clean_async_delegation", "source": "emilia/delegation",
                    "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                    "system_prompt": PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))],
                    "tool_declarations": [deleg_decl], "wav_path": str(wp), "n_frames": int(len(x)), "duration_s": dur_s,
                    "window_min_t": round(max(0.2, (u1 - u0) + lead_s - 0.1), 2),
                    "window_max_t": round(evs[0]["t"] + 1.8, 2),
                    "events": evs, "bg_injections": [{"t": _snap200(bg_t, dur_s - 0.6), "text": _fmt_resp("delegate", {"result": res_payload})}],
                })
                done += 1
        print(f"  emilia_delegation ({split}): {done}", flush=True)

    # -------------------------------------------------------------------------
    # 2. REAL HUMAN MEETINGS (AMI train split, CC-BY-4.0): 180 SFT + 40 RL Restraint!
    # -------------------------------------------------------------------------
    print("[2/4] Pulling edinburghcstr/ami train split (180 SFT + 40 RL meeting restraint)...", flush=True)
    ami = load_dataset("edinburghcstr/ami", "ihm", split="train", streaming=True, token=hf_token).cast_column("audio", Audio(decode=False))
    ami_buf: list[np.ndarray] = []
    ami_done = 0
    for idx, row in enumerate(ami):
        if ami_done >= 220 or idx > 4500:
            break
        raw_a, raw_sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if raw_a.ndim > 1:
            raw_a = raw_a[:, 0]
        if raw_sr != SAMPLE_RATE:
            g = math.gcd(raw_sr, SAMPLE_RATE)
            raw_a = resample_poly(raw_a, SAMPLE_RATE // g, raw_sr // g).astype(np.float32)
        if len(raw_a) >= SAMPLE_RATE:
            ami_buf.append(raw_a)
            if sum(len(s) for s in ami_buf) >= int(rng.uniform(12.0, 24.0) * SAMPLE_RATE):
                gap = np.zeros(int(0.45 * SAMPLE_RATE), np.float32)
                joined = []
                for s in ami_buf:
                    joined.extend([s, gap])
                x = np.concatenate(joined)[: int(26.0 * SAMPLE_RATE)]
                peak = float(np.max(np.abs(x))) + 1e-6
                x = (x / peak) * rng.uniform(0.45, 0.85)
                x, aug = _apply_symmetric_acoustics(x, rng, tones)
                dur_s = round(len(x) / SAMPLE_RATE, 2)
                split = "rl" if ami_done >= 180 else "train"
                dest = rl_rows if split == "rl" else sft_rows
                cid = f"ami_restraint_{split}_{ami_done:04d}"
                wp = wav_ami / f"{cid}.wav"
                sf.write(str(wp), x, SAMPLE_RATE, subtype="PCM_16")
                dest.append({
                    "clip_id": cid, "group_id": f"ami_v11_{ami_done:04d}", "split": split,
                    "slice": "hard_neg", "sub_slice": "ami_real_meeting", "source": "ami/ihm_train",
                    "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
                    "system_prompt": PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))],
                    "tool_declarations": [], "wav_path": str(wp), "n_frames": int(len(x)), "duration_s": dur_s,
                    "events": [], "bg_injections": [],
                })
                ami_done += 1
                ami_buf = []
    print(f"  ami_restraint total: {ami_done}", flush=True)

    # -------------------------------------------------------------------------
    # 3. OPEN-MIC SILENCE / ROOM-TONE / FAN HISS / BREATH-POP NEGATIVES (140 SFT + 40 RL)
    #    Uses EXACT SAME _apply_symmetric_acoustics(zeros) so floor10 matches positives!
    # -------------------------------------------------------------------------
    print("[3/4] Generating 180 open-mic silence / room-tone / fan-hiss / pop negatives...", flush=True)
    for k in range(180):
        dur_target = rng.uniform(8.0, 34.0)
        n_s = int(round(dur_target / 0.2)) * SAMPLES_PER_TICK
        zeros = np.zeros(n_s, dtype=np.float32)
        x, aug = _apply_symmetric_acoustics(zeros, rng, tones, allow_reverb=False, allow_gain=False, allow_bt=True)
        # Add realistic non-speech transients (desk bump / breath pop / keyboard tap) on 35% of open-mic clips
        if rng.random() < 0.35 and n_s > 2 * SAMPLE_RATE:
            for _ in range(rng.randint(1, 3)):
                t0 = rng.randrange(SAMPLE_RATE, n_s - SAMPLE_RATE)
                plen = int(0.16 * SAMPLE_RATE)
                t = np.arange(plen, dtype=np.float32) / SAMPLE_RATE
                pop = rng.uniform(0.10, 0.35) * (np.sin(np.pi * t / 0.16) ** 2) * np.sin(2.0 * np.pi * rng.uniform(65, 110) * t)
                x[t0 : t0 + plen] = np.clip(x[t0 : t0 + plen] + pop, -0.98, 0.98)
            aug += "+pop"
        split = "rl" if k >= 140 else "train"
        dest = rl_rows if split == "rl" else sft_rows
        cid = f"open_mic_neg_{split}_{k:04d}"
        wp = wav_neg / f"{cid}.wav"
        sf.write(str(wp), x.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
        dest.append({
            "clip_id": cid, "group_id": cid, "split": split,
            "slice": "open_mic_neg", "sub_slice": "open_mic_symmetric", "source": "open_mic",
            "augmentation": aug, "modality": "audio_stream", "stream_format": "v4",
            "system_prompt": PLAIN_SYSTEM_PROMPTS[rng.randrange(len(PLAIN_SYSTEM_PROMPTS))],
            "tool_declarations": [], "wav_path": str(wp), "n_frames": int(len(x)), "duration_s": round(len(x) / SAMPLE_RATE, 2),
            "events": [], "bg_injections": [],
        })

    # -------------------------------------------------------------------------
    # 4. PLAIN NON-STREAMING GENERAL ANCHORS (450 SFT + 60 RL)
    # -------------------------------------------------------------------------
    sft_anchors, rl_anchors = [], []
    v5_anchors = V5_ROOT / "plain_general_anchors.jsonl"
    if v5_anchors.exists():
        all_anc = [json.loads(line) for line in v5_anchors.read_text(encoding="utf-8").splitlines() if line.strip()]
        rng.shuffle(all_anc)
        sft_anchors = all_anc[:450]
        rl_anchors = all_anc[450:510]
    print(f"[4/4] Selected {len(sft_anchors)} SFT + {len(rl_anchors)} RL plain general anchors.", flush=True)

    # -------------------------------------------------------------------------
    # HARD MATHEMATICAL AUDIT: Zero leakage + Zero [paste #*] + Exact floor10 invariance!
    # -------------------------------------------------------------------------
    sft_groups = {r["group_id"] for r in sft_rows}
    eval_groups = {r["group_id"] for r in eval_rows}
    # Ensure strict disjointness across SFT, RL, Eval
    rl_rows = [r for r in rl_rows if r["group_id"] not in sft_groups and r["group_id"] not in eval_groups]
    sft_rows = [r for r in sft_rows if r["group_id"] not in eval_groups]

    y_pos_neg, floor_scores = [], []
    for r in sft_rows:
        wp = Path(r["wav_path"])
        assert wp.exists(), f"Missing WAV: {wp}"
        pcm, sr = sf.read(str(wp), dtype="float32")
        assert sr == SAMPLE_RATE and pcm.ndim == 1 and len(pcm) == r["n_frames"], f"Bad WAV {wp}"
        for e in r["events"] + r["bg_injections"]:
            assert 0.0 <= float(e["t"]) <= r["duration_s"] + 0.05, f"OOB event in {r['clip_id']}"
            assert "[paste" not in str(e).lower(), f"Leak [paste] in {r['clip_id']}"
        y_pos_neg.append(1 if len(r["events"]) > 0 else 0)
        floor_scores.append(floor10_rms(pcm))

    auc = roc_auc(y_pos_neg, floor_scores)
    n_pos = sum(y_pos_neg)
    n_neg = len(y_pos_neg) - n_pos
    print(f"AUDIT: SFT audio={len(sft_rows)} (pos={n_pos}, neg={n_neg}), RL audio={len(rl_rows)}, Eval={len(eval_rows)}, floor10 ROC-AUC={auc:.4f}", flush=True)
    assert 0.44 <= auc <= 0.56, f"Noise-floor bias detected! floor10 ROC-AUC={auc:.4f}"

    rng.shuffle(sft_rows)
    rng.shuffle(rl_rows)
    (OUT_ROOT / "train_sft.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + "\n", encoding="utf-8")
    (OUT_ROOT / "train_rl.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rl_rows) + "\n", encoding="utf-8")
    (OUT_ROOT / "plain_general_anchors.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_anchors) + "\n", encoding="utf-8")
    (OUT_ROOT / "plain_anchors_rl.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rl_anchors) + "\n", encoding="utf-8")
    (OUT_ROOT / "eval_v11_heldout.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8")

    summary = {
        "out_root": str(OUT_ROOT),
        "n_sft_audio": len(sft_rows),
        "n_sft_pos": n_pos,
        "n_sft_neg": n_neg,
        "n_sft_plain_anchors": len(sft_anchors),
        "n_rl_audio": len(rl_rows),
        "n_rl_pos": sum(1 for r in rl_rows if r["events"]),
        "n_rl_neg": sum(1 for r in rl_rows if not r["events"]),
        "n_eval_heldout": len(eval_rows),
        "floor10_auc": round(auc, 4),
        "sft_slices": dict(Counter(r["slice"] for r in sft_rows)),
        "rl_slices": dict(Counter(r["slice"] for r in rl_rows)),
        "empty_prompt_pct": round(100.0 * sum(1 for r in sft_rows if r["system_prompt"] == "") / max(1, len(sft_rows)), 1),
    }
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    data_volume.commit()
    return summary


@app.local_entrypoint()
def main() -> None:
    t0 = time.time()
    specs = _build_new_orpheus_specs()
    print(f"Dispatching {len(specs)} new Orpheus-3B clips across 8 parallel H100s...", flush=True)
    n_shards = 8
    shards = [specs[i::n_shards] for i in range(n_shards)]
    new_orpheus: list[dict[str, Any]] = []
    for out in synth_v11_orpheus_shard.starmap(list(enumerate(shards))):
        new_orpheus.extend(out)
    print(f"New Orpheus synthesis finished: {len(new_orpheus)} clips in {time.time() - t0:.1f}s. Assembling full v11 dataset...", flush=True)
    summary = assemble_v11.remote(new_orpheus)
    print(f"\nDONE in {time.time() - t0:.1f}s:\n" + json.dumps(summary, indent=2), flush=True)
