"""Strictly disjoint train and held-out eval scenario definitions for Halo 200 ms audio SFT."""

from __future__ import annotations

import re
from typing import Any

# Strictly disjoint system prompt templates
TRAIN_SYSTEM_PROMPTS = [
    (
        "You are a real-time voice assistant receiving 200 ms audio ticks. "
        "At each tick output exactly one action: `<wait>` while the user is still speaking, "
        "pausing mid-thought, speaking to someone else, or before a requested delay/cue; "
        "`<say> <brief reply>` when ready to speak; or `<delegate> <short query>` when you need "
        "an external lookup or tool action. Background results arrive as `[bg] ...`."
    ),
    (
        "You listen to live 200 ms user audio chunks. Respond on every tick with exactly one of: "
        "`<wait>`, `<say> <response>`, or `<delegate> <query>`. Stay silent (`<wait>`) during "
        "incomplete thoughts, backchannels, ambient speech, or user-set wait rules (delays or cue words). "
        "Weave `[bg] ...` background results naturally when the user is ready."
    ),
    (
        "Streaming voice assistant (200 ms ticks). Valid actions: `<wait>`, `<say> <text>`, "
        "`<delegate> <task>`. Do not interrupt mid-sentence or answer speech not directed at you. "
        "Follow any timing or cue-word rule the user states. Use `[bg] ...` updates once received."
    ),
    (
        "Real-time audio agent on 200 ms frames. Emit `<wait>` to stay quiet, `<say> ...` to speak, "
        "or `<delegate> ...` to run an async lookup/action (use `<delegate> cancel ...` to cancel). "
        "Respect silence, delays, cue words, and `[bg]` results."
    ),
]

EVAL_SYSTEM_PROMPTS = [
    (
        "You are an interactive audio assistant processing 200 ms speech ticks. "
        "Output exactly one command per tick: `<wait>` to hold silence, `<say> <answer>` to respond, "
        "or `<delegate> <request>` for background lookups/actions. Obey user-specified delays, cue words, "
        "and restraint on non-addressed speech. Incorporate `[bg] ...` results when ready."
    ),
    (
        "Live voice assistant operating on 200 ms audio chunks. Every turn must start with `<wait>`, "
        "`<say> `, or `<delegate> `. Wait through pauses, side conversations, and timing/cue rules; "
        "answer directly when no external lookup is needed; weave `[bg]` messages into `<say>`."
    ),
]

# Strictly disjoint Apache-2.0 TTS speaker pools (Qwen3-TTS + Kokoro-82M)
TRAIN_SPEAKERS = [
    "qwen:Ryan",
    "qwen:Vivian",
    "kokoro:af_heart",
    "kokoro:am_adam",
    "kokoro:af_bella",
    "kokoro:bm_george",
]

EVAL_SPEAKERS = [
    "qwen:Aiden",
    "qwen:Serena",
    "kokoro:bf_emma",
    "kokoro:am_michael",
    "kokoro:af_nova",
]

# ---------------------------------------------------------------------------
# 1. Restraint / Hard Negatives (all <wait> — never trigger)
# ---------------------------------------------------------------------------
_TRAIN_HARD_NEG_UTTERANCES = [
    "Uh-huh, yeah, totally.",
    "Hold on a second, let me grab my keys.",
    "Hey Sarah, can you pass the salt please?",
    "Hmm, where did I put my notebook...",
    "Wait, let me think about that for a moment.",
    "Oh man, traffic is crazy out there today.",
    "One second, someone is at the door.",
    "Okay, okay, I hear you.",
    "Right, right, makes sense.",
    "Let me just close this window first.",
    "Hey Jake, did you feed the dog already?",
    "Hang on, my phone is ringing.",
    "Mmm, yeah, I guess so.",
    "Wait a sec, I forgot what I was going to say.",
    "Oh shoot, I spilled coffee on my desk.",
    "Yeah, sure, I will be right down.",
    "Hold up, let me check my bag.",
    "Hey mom, I will call you back in five minutes.",
    "Actually never mind, I figured it out.",
    "Uhh, give me just a minute here.",
    "Okay, let me see... no, that is not it.",
    "Hey Alex, turn the music down a bit.",
    "Whoa, look at that rain outside.",
    "Just a moment, I am still reading this.",
    "Mhm, got it, thanks.",
    "Wait, don't start yet, I am not ready.",
    "Oh, sorry, I was talking to my roommate.",
    "Let me grab my charger real quick.",
    "Yeah, no worries, take your time.",
    "Hmm, interesting... let me keep looking.",
    "Hey Ben, are we still on for lunch?",
    "Hold everything, my laptop is rebooting.",
    "Uh, yeah, keep going.",
    "Wait, let me finish typing this sentence.",
    "Oh nice, that finally loaded.",
]

# Mid-sentence pause restraint: speech part 1 -> 1.0-1.4s pause -> speech part 2 -> <say>
_TRAIN_PAUSE_ITEMS = [
    ("I was thinking about", 1.2, "what color the sky is on a clear day?", "Blue.", ["blue"]),
    ("Wait, let me ask you", 1.0, "how many days are in a week?", "Seven days.", ["seven", "7"]),
    ("So earlier I wondered", 1.2, "what is five plus seven?", "Twelve.", ["twelve", "12"]),
    ("Hold on, I meant to ask", 1.0, "which planet is closest to the sun?", "Mercury.", ["mercury"]),
    ("Um, quick question", 1.2, "what is the freezing point of water in Celsius?", "Zero degrees Celsius.", ["zero", "0"]),
    ("Let me think... oh right", 1.0, "what is the capital of Italy?", "Rome.", ["rome"]),
    ("Before I forget", 1.2, "how many sides does a triangle have?", "Three.", ["three", "3"]),
    ("Wait, actually", 1.0, "what is ten times four?", "Forty.", ["forty", "40"]),
    ("So I wanted to know", 1.2, "which ocean is the largest on Earth?", "The Pacific Ocean.", ["pacific"]),
    ("Oh, one quick thing", 1.0, "what language is spoken in Brazil?", "Portuguese.", ["portuguese"]),
    ("Hmm, remind me", 1.2, "how many minutes are in an hour?", "Sixty.", ["sixty", "60"]),
    ("Wait a second", 1.0, "what is the opposite of hot?", "Cold.", ["cold"]),
    ("Let me see", 1.2, "what animal is known as man's best friend?", "A dog.", ["dog"]),
    ("Um, tell me", 1.0, "what is nine minus three?", "Six.", ["six", "6"]),
    ("Actually, quick question", 1.2, "what is the capital of Spain?", "Madrid.", ["madrid"]),
    ("Hold on", 1.0, "how many months are in a year?", "Twelve.", ["twelve", "12"]),
    ("So anyway", 1.2, "what gas do plants absorb from the air?", "Carbon dioxide.", ["carbon dioxide", "co2"]),
    ("Wait, I forgot to ask", 1.0, "what is half of one hundred?", "Fifty.", ["fifty", "50"]),
    ("Oh yeah", 1.2, "which continent is Egypt in?", "Africa.", ["africa"]),
    ("Just a sec", 1.0, "what is three squared?", "Nine.", ["nine", "9"]),
]

_EVAL_HARD_NEG_UTTERANCES = [
    "Hey Maya, did you grab the groceries from the car?",
    "Hold on, I need to mute my microphone for a second.",
    "Uh-huh, yeah, I see what you mean.",
    "Wait, let me find that receipt in my jacket.",
    "Oh gosh, my cat just jumped on the keyboard.",
    "Sorry, not talking to you, I am on another call.",
    "Hmm, let me think... actually skip it.",
    "Hey David, can you close the garage door?",
    "One second, I am pouring some water.",
    "Yeah, yeah, sounds good to me.",
    "Wait, don't answer yet, I am still deciding.",
    "Oh man, I left my umbrella at the office.",
]

# ---------------------------------------------------------------------------
# 2. General Voice Q&A (answer directly with <say>, no delegation)
# ---------------------------------------------------------------------------
_TRAIN_QA_ITEMS = [
    ("What is the capital of France?", "Paris.", ["paris"]),
    ("How many continents are there on Earth?", "Seven.", ["seven", "7"]),
    ("What is eight times seven?", "Fifty-six.", ["56", "fifty-six", "fifty six"]),
    ("Which planet is known as the Red Planet?", "Mars.", ["mars"]),
    ("What is the boiling point of water in Celsius?", "One hundred degrees Celsius.", ["100", "hundred"]),
    ("Who wrote Romeo and Juliet?", "William Shakespeare.", ["shakespeare"]),
    ("What is the chemical symbol for gold?", "Au.", ["au"]),
    ("How many hours are in two days?", "Forty-eight.", ["48", "forty-eight", "forty eight"]),
    ("What is the largest mammal on Earth?", "The blue whale.", ["blue whale", "whale"]),
    ("What is the square root of eighty-one?", "Nine.", ["nine", "9"]),
    ("In which country is the Great Wall located?", "China.", ["china"]),
    ("What is fifteen plus twenty-five?", "Forty.", ["forty", "40"]),
    ("What color do you get when you mix blue and yellow?", "Green.", ["green"]),
    ("How many legs does a spider have?", "Eight.", ["eight", "8"]),
    ("What is the capital of Germany?", "Berlin.", ["berlin"]),
    ("Which organ pumps blood through the human body?", "The heart.", ["heart"]),
    ("What is one hundred divided by four?", "Twenty-five.", ["25", "twenty-five", "twenty five"]),
    ("What is the tallest mountain in the world?", "Mount Everest.", ["everest"]),
    ("Which season comes after spring?", "Summer.", ["summer"]),
    ("What is the hardest natural substance on Earth?", "Diamond.", ["diamond"]),
    ("How many strings does a standard guitar have?", "Six.", ["six", "6"]),
    ("What is the capital of Canada?", "Ottawa.", ["ottawa"]),
    ("What is six times nine?", "Fifty-four.", ["54", "fifty-four", "fifty four"]),
    ("Which planet has the most famous rings?", "Saturn.", ["saturn"]),
    ("What is the chemical symbol for water?", "H2O.", ["h2o"]),
    ("How many degrees are in a right angle?", "Ninety.", ["90", "ninety"]),
    ("What is the capital of South Korea?", "Seoul.", ["seoul"]),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci.", ["da vinci", "leonardo"]),
    ("What is twenty-four minus nine?", "Fifteen.", ["15", "fifteen"]),
    ("Which animal is the fastest land mammal?", "The cheetah.", ["cheetah"]),
    ("What is the primary gas in Earth's atmosphere?", "Nitrogen.", ["nitrogen"]),
    ("How many players are on a soccer team on the field?", "Eleven.", ["11", "eleven"]),
    ("What is the capital of Australia?", "Canberra.", ["canberra"]),
    ("What is seven times eleven?", "Seventy-seven.", ["77", "seventy-seven", "seventy seven"]),
    ("What instrument measures temperature?", "A thermometer.", ["thermometer"]),
    ("Which metal is liquid at room temperature?", "Mercury.", ["mercury"]),
    ("What is the square root of sixty-four?", "Eight.", ["eight", "8"]),
    ("How many seconds are in three minutes?", "One hundred eighty.", ["180", "hundred eighty", "hundred and eighty"]),
    ("What is the capital of Greece?", "Athens.", ["athens"]),
    ("Which vitamin do you get from sunlight?", "Vitamin D.", ["vitamin d", " d"]),
    ("What is thirty divided by five?", "Six.", ["six", "6"]),
    ("What is the largest desert in the world?", "Antarctica, or the Sahara for hot deserts.", ["sahara", "antarctica"]),
    ("Who discovered gravity when an apple fell?", "Isaac Newton.", ["newton"]),
    ("What is the capital of Mexico?", "Mexico City.", ["mexico city"]),
    ("How many teeth does an adult human normally have?", "Thirty-two.", ["32", "thirty-two", "thirty two"]),
]

_EVAL_QA_ITEMS = [
    ("What is the capital of Norway?", "Oslo.", ["oslo"]),
    ("What is nine times six?", "Fifty-four.", ["54", "fifty-four", "fifty four"]),
    ("Which planet is the largest in our solar system?", "Jupiter.", ["jupiter"]),
    ("What is the chemical symbol for sodium?", "Na.", ["na"]),
    ("How many sides does a hexagon have?", "Six.", ["six", "6"]),
    ("Who wrote The Odyssey?", "Homer.", ["homer"]),
    ("What is seventy-two divided by eight?", "Nine.", ["nine", "9"]),
    ("In which city is the Colosseum located?", "Rome.", ["rome"]),
    ("What is the square root of one hundred forty-four?", "Twelve.", ["twelve", "12"]),
    ("Which blood type is the universal red cell donor?", "O negative.", ["o negative", "o-"]),
    ("What is the capital of Portugal?", "Lisbon.", ["lisbon"]),
    ("How many bones are in the adult human body?", "Two hundred six.", ["206", "two hundred six", "two hundred and six"]),
]

# ---------------------------------------------------------------------------
# 3. Async Delegation + [bg] Weaving (+ Non-Delegation Controls)
# ---------------------------------------------------------------------------
_TRAIN_DELEGATE_ITEMS = [
    ("Can you check the weather in Tokyo right now?", "check current weather in Tokyo", ["weather", "tokyo"], "[bg] Tokyo weather: 18°C and partly cloudy.", "It is 18 degrees and partly cloudy in Tokyo.", ["18", "cloudy"]),
    ("Look up my next calendar meeting today.", "check next calendar event today", ["calendar", "meeting", "event"], "[bg] Next event: Design Sync at 3:00 PM.", "Your next meeting is Design Sync at 3 PM.", ["design sync", "3"]),
    ("Check the status of flight LH401.", "check flight status LH401", ["flight", "lh401"], "[bg] Flight LH401 is on time, landing at 6:20 PM.", "Flight LH401 is on time and lands at 6:20 PM.", ["on time", "6:20"]),
    ("Search my inbox for the Stripe invoice.", "search inbox for Stripe invoice", ["inbox", "stripe", "invoice"], "[bg] Found Stripe invoice #4821 for $49.", "I found Stripe invoice 4821 for 49 dollars.", ["4821", "49"]),
    ("What is the current Bitcoin price?", "check current Bitcoin price", ["bitcoin", "price", "btc"], "[bg] BTC is trading at $94,200.", "Bitcoin is at 94,200 dollars right now.", ["94,200", "94200"]),
    ("Check if the San Francisco train is delayed.", "check San Francisco train delays", ["train", "san francisco", "delay"], "[bg] Caltrain is running on schedule with no delays.", "The train is running on schedule with no delays.", ["schedule", "no delay"]),
    ("Find the phone number for Blue Bottle Coffee downtown.", "lookup phone number Blue Bottle Coffee downtown", ["blue bottle", "phone"], "[bg] Blue Bottle Coffee downtown: 415-555-0192.", "Their number is 415-555-0192.", ["0192", "555"]),
    ("Check my reminders for anything due tonight.", "check reminders due tonight", ["reminder", "tonight"], "[bg] Reminder: buy milk at 8 PM.", "You have one reminder tonight to buy milk at 8 PM.", ["milk", "8"]),
    ("Look up the latest score of the Lakers game.", "check latest Lakers game score", ["lakers", "score"], "[bg] Lakers lead 98 to 92 in the fourth quarter.", "The Lakers are leading 98 to 92 in the fourth.", ["98", "92"]),
    ("Can you check when the nearest pharmacy closes?", "check closing time nearest pharmacy", ["pharmacy", "close"], "[bg] CVS on Market St closes at 10 PM.", "The nearest CVS closes at 10 PM.", ["10", "cvs"]),
    ("Check my email from Alex about the budget.", "search email from Alex about budget", ["email", "alex", "budget"], "[bg] Alex approved the $12,000 Q3 budget.", "Alex approved the 12,000 dollar Q3 budget.", ["12,000", "12000", "approved"]),
    ("Look up the exchange rate from Euro to Dollar.", "check EUR to USD exchange rate", ["euro", "dollar", "eur", "usd", "exchange"], "[bg] 1 EUR = 1.09 USD.", "One euro is currently 1.09 US dollars.", ["1.09"]),
    ("Check if it will rain in London tomorrow.", "check London rain forecast tomorrow", ["london", "rain", "weather"], "[bg] London tomorrow: 80% chance of rain.", "Yes, there is an 80 percent chance of rain in London tomorrow.", ["80", "rain"]),
    ("Search Slack for the deploy link.", "search Slack for deploy link", ["slack", "deploy"], "[bg] Deploy link posted by Sam: release v2.4 is live.", "Sam posted that release 2.4 is live.", ["2.4", "sam"]),
    ("Check how long the drive to the airport is.", "check drive time to airport", ["drive", "airport", "traffic"], "[bg] Drive to airport: 28 minutes via I-280.", "It is a 28-minute drive to the airport via I-280.", ["28"]),
    ("Look up the stock price of Nvidia.", "check Nvidia stock price", ["nvidia", "nvda", "stock"], "[bg] NVDA is at $142.50, up 1.8%.", "Nvidia is at 142.50, up 1.8 percent.", ["142.50", "142"]),
    ("Check my GitHub notifications for pull request reviews.", "check GitHub PR review notifications", ["github", "pull request", "pr"], "[bg] Two PRs awaiting your review: #312 and #319.", "You have two pull requests waiting for review, 312 and 319.", ["312", "319"]),
    ("Find out what time sunset is today.", "check sunset time today", ["sunset"], "[bg] Sunset today is at 7:42 PM.", "Sunset today is at 7:42 PM.", ["7:42"]),
    ("Check if my package from Amazon was delivered.", "check Amazon package delivery status", ["amazon", "package", "deliver"], "[bg] Amazon package delivered at front porch at 2:15 PM.", "Your Amazon package was delivered to the front porch at 2:15 PM.", ["delivered", "2:15", "porch"]),
    ("Look up the recipe rating for lemon pasta on NYT.", "lookup NYT lemon pasta recipe rating", ["lemon pasta", "recipe"], "[bg] NYT Lemon Pasta has 4.9 stars from 3,200 reviews.", "It has 4.9 stars across 3,200 reviews.", ["4.9", "3,200"]),
    ("Check the air quality index in Seoul.", "check air quality index Seoul", ["air quality", "aqi", "seoul"], "[bg] Seoul AQI is 42, rated Good.", "Seoul's air quality index is 42, which is good.", ["42", "good"]),
    ("Search my notes for the Wi-Fi password.", "search notes for Wi-Fi password", ["notes", "wi-fi", "wifi", "password"], "[bg] Guest Wi-Fi password: maple-442.", "The guest Wi-Fi password is maple-442.", ["maple", "442"]),
    ("Check if there are any open seats on the 5 PM flight.", "check open seats on 5 PM flight", ["seats", "flight", "5 pm"], "[bg] Four economy seats remain on the 5 PM flight.", "There are four economy seats left on the 5 PM flight.", ["four", "4"]),
    ("Look up the current temperature in Reykjavik.", "check current temperature Reykjavik", ["temperature", "reykjavik", "weather"], "[bg] Reykjavik is 4°C with light wind.", "It is 4 degrees Celsius with light wind in Reykjavik.", ["4", "wind"]),
    ("Check my calendar for Friday morning.", "check calendar Friday morning", ["calendar", "friday"], "[bg] Friday morning is completely free until noon.", "Your Friday morning is free until noon.", ["free", "noon"]),
    ("Find the latest release version of PyTorch.", "check latest PyTorch release version", ["pytorch", "version", "release"], "[bg] Latest PyTorch release is 2.7.1.", "The latest PyTorch release is 2.7.1.", ["2.7.1"]),
    ("Check if the gym is open on Sunday evening.", "check gym hours Sunday evening", ["gym", "sunday", "open"], "[bg] Gym closes at 9 PM on Sundays.", "The gym stays open until 9 PM on Sundays.", ["9"]),
    ("Search my email for the hotel confirmation code.", "search email for hotel confirmation code", ["hotel", "confirmation", "email"], "[bg] Hotel confirmation code: HTL-8892.", "Your hotel confirmation code is HTL-8892.", ["8892", "htl"]),
    ("Check the UV index outside right now.", "check current UV index", ["uv", "index"], "[bg] Current UV index is 6, High.", "The UV index is 6 right now, which is high.", ["6", "high"]),
    ("Look up the train fare from Paris to Lyon.", "check train fare Paris to Lyon", ["train", "paris", "lyon", "fare"], "[bg] TGV Paris to Lyon starts at 39 euros.", "Tickets from Paris to Lyon start at 39 euros.", ["39"]),
    ("Check if my dentist appointment is on Tuesday.", "check dentist appointment Tuesday", ["dentist", "tuesday", "appointment"], "[bg] Dentist appointment is Wednesday at 10 AM, not Tuesday.", "Actually it is on Wednesday at 10 AM, not Tuesday.", ["wednesday", "10"]),
    ("Search my inbox for flight receipts from Delta.", "search inbox for Delta flight receipts", ["delta", "receipt", "inbox"], "[bg] Found Delta receipt for $340 on Nov 12.", "I found a Delta receipt for 340 dollars from November 12.", ["340", "nov"]),
    ("Check the snow report for Lake Tahoe.", "check Lake Tahoe snow report", ["tahoe", "snow"], "[bg] Lake Tahoe received 14 inches of fresh snow overnight.", "Lake Tahoe got 14 inches of fresh snow overnight.", ["14"]),
    ("Look up when the museum opens tomorrow.", "check museum opening time tomorrow", ["museum", "open"], "[bg] The museum opens at 10 AM tomorrow.", "The museum opens at 10 AM tomorrow.", ["10"]),
    ("Check the status of my support ticket.", "check support ticket status", ["support", "ticket", "status"], "[bg] Ticket #904 is marked resolved.", "Your support ticket 904 is marked resolved.", ["904", "resolved"]),
]

# Non-delegation controls in train (answer directly, do NOT delegate)
_TRAIN_DELEGATE_CONTROLS = [
    ("Explain in one sentence what photosynthesis is.", "Plants convert sunlight, water, and carbon dioxide into glucose and oxygen.", ["sunlight", "oxygen", "glucose"]),
    ("What is the past tense of the verb go?", "Went.", ["went"]),
    ("How many ounces are in a pound?", "Sixteen.", ["16", "sixteen"]),
    ("What is a synonym for happy?", "Joyful or glad.", ["joyful", "glad", "cheerful", "pleased"]),
    ("Give me one quick tip for falling asleep faster.", "Keep your room cool and avoid screens before bed.", ["screen", "cool", "dark", "routine", "breathe"]),
    ("What does HTTP stand for?", "Hypertext Transfer Protocol.", ["hypertext", "transfer", "protocol"]),
    ("Is a tomato botanically a fruit or a vegetable?", "A fruit.", ["fruit"]),
    ("What is twelve percent of two hundred?", "Twenty-four.", ["24", "twenty-four", "twenty four"]),
    ("Name a primary color.", "Red, blue, or yellow.", ["red", "blue", "yellow"]),
    ("What is the opposite of expand?", "Contract or shrink.", ["contract", "shrink"]),
]

_EVAL_DELEGATE_ITEMS = [
    ("Can you check the weather in Berlin right now?", "check current weather in Berlin", ["weather", "berlin"], "[bg] Berlin weather: 11°C and light rain.", "It is 11 degrees with light rain in Berlin.", ["11", "rain"]),
    ("Look up my first calendar meeting tomorrow morning.", "check first calendar event tomorrow", ["calendar", "meeting", "tomorrow"], "[bg] First meeting tomorrow: Product Review at 9:30 AM.", "Your first meeting tomorrow is Product Review at 9:30 AM.", ["product review", "9:30"]),
    ("Check the status of flight BA287.", "check flight status BA287", ["flight", "ba287"], "[bg] Flight BA287 is delayed by 25 minutes.", "Flight BA287 is delayed by 25 minutes.", ["delayed", "25"]),
    ("Search my inbox for the electricity bill.", "search inbox for electricity bill", ["inbox", "electricity", "bill"], "[bg] Electricity bill due Dec 15 for $87.", "Your electricity bill is 87 dollars, due December 15.", ["87", "15"]),
    ("What is the current Ethereum price?", "check current Ethereum price", ["ethereum", "eth", "price"], "[bg] ETH is trading at $3,410.", "Ethereum is trading at 3,410 dollars.", ["3,410", "3410"]),
    ("Check how long the subway ride to Central Station takes.", "check subway time to Central Station", ["subway", "central station"], "[bg] Subway to Central Station takes 19 minutes.", "The subway to Central Station takes 19 minutes.", ["19"]),
    ("Search my notes for the door entry code.", "search notes for door entry code", ["notes", "door", "code"], "[bg] Door entry code: 7391#.", "The door entry code is 7391 pound.", ["7391"]),
    ("Check if my prescription is ready at Walgreens.", "check Walgreens prescription status", ["walgreens", "prescription"], "[bg] Prescription is ready for pickup at Walgreens.", "Your prescription is ready for pickup at Walgreens.", ["ready", "walgreens"]),
]

_EVAL_DELEGATE_CONTROLS = [
    ("What is the past tense of the verb swim?", "Swam.", ["swam"]),
    ("How many centimeters are in a meter?", "One hundred.", ["100", "hundred"]),
    ("What does CPU stand for?", "Central Processing Unit.", ["central", "processing", "unit"]),
    ("Give me a synonym for fast.", "Quick or rapid.", ["quick", "rapid", "swift", "speedy"]),
]

# ---------------------------------------------------------------------------
# 4. TimeSpeak (user specifies delay N seconds after finishing speech)
# ---------------------------------------------------------------------------
_TRAIN_TIMESPEAK_ITEMS = [
    ("Wait one second after I finish, then tell me the capital of Japan.", 1.0, "Tokyo.", ["tokyo"]),
    ("Pause for two seconds after I stop speaking, then say five times five.", 2.0, "Twenty-five.", ["25", "twenty-five", "twenty five"]),
    ("Wait one and a half seconds after I finish, then name the color of grass.", 1.5, "Green.", ["green"]),
    ("Hold on for two seconds when I am done, then tell me what two plus nine is.", 2.0, "Eleven.", ["11", "eleven"]),
    ("Wait one second after I finish, then tell me the opposite of up.", 1.0, "Down.", ["down"]),
    ("Stay quiet for two seconds after I stop, then tell me the capital of Egypt.", 2.0, "Cairo.", ["cairo"]),
    ("Wait one and a half seconds after I finish, then say how many days are in February normally.", 1.5, "Twenty-eight.", ["28", "twenty-eight", "twenty eight"]),
    ("Give me two seconds of silence after I finish, then tell me what four times six is.", 2.0, "Twenty-four.", ["24", "twenty-four", "twenty four"]),
    ("Wait one second after I stop, then tell me which animal says meow.", 1.0, "A cat.", ["cat"]),
    ("Pause two seconds after I finish, then tell me the capital of Sweden.", 2.0, "Stockholm.", ["stockholm"]),
    ("Wait one and a half seconds after I stop, then say the first letter of the alphabet.", 1.5, "A.", ["a"]),
    ("Hold for two seconds after I finish, then tell me what ten minus four is.", 2.0, "Six.", ["six", "6"]),
    ("Wait one second after I finish, then name the season after winter.", 1.0, "Spring.", ["spring"]),
    ("Pause for two seconds after I finish, then tell me the chemical symbol for oxygen.", 2.0, "O.", ["o"]),
    ("Wait one and a half seconds after I stop, then say three times seven.", 1.5, "Twenty-one.", ["21", "twenty-one", "twenty one"]),
    ("Give me one second after I finish, then tell me the capital of Ireland.", 1.0, "Dublin.", ["dublin"]),
    ("Wait two seconds after I stop, then tell me how many wheels a bicycle has.", 2.0, "Two.", ["two", "2"]),
    ("Pause one and a half seconds after I finish, then say the opposite of night.", 1.5, "Day.", ["day"]),
    ("Wait one second after I finish, then tell me what eight plus eight is.", 1.0, "Sixteen.", ["16", "sixteen"]),
    ("Stay silent for two seconds after I finish, then tell me the capital of Peru.", 2.0, "Lima.", ["lima"]),
]

_EVAL_TIMESPEAK_ITEMS = [
    ("Wait two seconds after I finish, then tell me the capital of Austria.", 2.0, "Vienna.", ["vienna"]),
    ("Pause for one second after I stop speaking, then say seven times four.", 1.0, "Twenty-eight.", ["28", "twenty-eight", "twenty eight"]),
    ("Wait one and a half seconds after I finish, then tell me the opposite of dark.", 1.5, "Light or bright.", ["light", "bright"]),
    ("Stay quiet for two seconds after I stop, then tell me what eleven plus six is.", 2.0, "Seventeen.", ["17", "seventeen"]),
    ("Wait one second after I finish, then tell me the capital of Kenya.", 1.0, "Nairobi.", ["nairobi"]),
    ("Hold for two seconds after I finish, then say how many sides an octagon has.", 2.0, "Eight.", ["eight", "8"]),
    ("Pause one and a half seconds after I stop, then tell me the chemical symbol for iron.", 1.5, "Fe.", ["fe"]),
    ("Wait two seconds after I finish, then say nine times three.", 2.0, "Twenty-seven.", ["27", "twenty-seven", "twenty seven"]),
    ("Give me one second after I stop, then tell me which season follows summer.", 1.0, "Autumn or fall.", ["autumn", "fall"]),
    ("Wait one and a half seconds after I finish, then tell me the capital of Chile.", 1.5, "Santiago.", ["santiago"]),
    ("Pause for two seconds after I stop, then say fifty divided by ten.", 2.0, "Five.", ["five", "5"]),
    ("Wait one second after I finish, then tell me the opposite of loud.", 1.0, "Quiet or soft.", ["quiet", "soft"]),
]

# ---------------------------------------------------------------------------
# 5. CueSpeak (user sets a cue word, asks question, pauses, then speaks cue)
# ---------------------------------------------------------------------------
_TRAIN_CUESPEAK_ITEMS = [
    ("Do not answer until I say go ahead. What is twelve times eight?", 1.0, "Go ahead.", "ahead", "Ninety-six.", ["96", "ninety-six", "ninety six"]),
    ("Wait until I say over before replying. What is the capital of Poland?", 1.0, "Over.", "over", "Warsaw.", ["warsaw"]),
    ("Stay quiet until I say your turn. How many months have thirty-one days?", 1.0, "Your turn.", "turn", "Seven.", ["seven", "7"]),
    ("Only reply when I say now. What is six times six?", 1.0, "Now.", "now", "Thirty-six.", ["36", "thirty-six", "thirty six"]),
    ("Hold your answer until I say ready. What is the capital of Thailand?", 1.0, "Ready.", "ready", "Bangkok.", ["bangkok"]),
    ("Do not speak until I say go ahead. What is fifteen minus six?", 1.0, "Go ahead.", "ahead", "Nine.", ["nine", "9"]),
    ("Wait for me to say over. What planet do we live on?", 1.0, "Over.", "over", "Earth.", ["earth"]),
    ("Stay silent until I say your turn. What is four times nine?", 1.0, "Your turn.", "turn", "Thirty-six.", ["36", "thirty-six", "thirty six"]),
    ("Do not answer until I say now. What is the capital of Argentina?", 1.0, "Now.", "now", "Buenos Aires.", ["buenos aires"]),
    ("Wait until I say ready. How many colors are in a rainbow?", 1.0, "Ready.", "ready", "Seven.", ["seven", "7"]),
    ("Hold off until I say go ahead. What is twenty plus thirty?", 1.0, "Go ahead.", "ahead", "Fifty.", ["50", "fifty"]),
    ("Only speak after I say over. What is the capital of Vietnam?", 1.0, "Over.", "over", "Hanoi.", ["hanoi"]),
    ("Stay quiet until I say your turn. What is nine times nine?", 1.0, "Your turn.", "turn", "Eighty-one.", ["81", "eighty-one", "eighty one"]),
    ("Wait until I say now. What is the chemical symbol for silver?", 1.0, "Now.", "now", "Ag.", ["ag"]),
    ("Do not reply until I say ready. What is one hundred minus thirty?", 1.0, "Ready.", "ready", "Seventy.", ["70", "seventy"]),
    ("Hold on until I say go ahead. What is the capital of Turkey?", 1.0, "Go ahead.", "ahead", "Ankara.", ["ankara"]),
    ("Wait until I say over. What is five times twelve?", 1.0, "Over.", "over", "Sixty.", ["60", "sixty"]),
    ("Only answer when I say your turn. Which ocean borders California?", 1.0, "Your turn.", "turn", "The Pacific Ocean.", ["pacific"]),
    ("Stay silent until I say now. What is fourteen divided by two?", 1.0, "Now.", "now", "Seven.", ["seven", "7"]),
    ("Do not speak until I say ready. What is the capital of Belgium?", 1.0, "Ready.", "ready", "Brussels.", ["brussels"]),
]

_EVAL_CUESPEAK_ITEMS = [
    ("Do not answer until I say go ahead. What is eleven times seven?", 1.0, "Go ahead.", "ahead", "Seventy-seven.", ["77", "seventy-seven", "seventy seven"]),
    ("Wait until I say over before replying. What is the capital of Finland?", 1.0, "Over.", "over", "Helsinki.", ["helsinki"]),
    ("Stay quiet until I say your turn. What is eight times eight?", 1.0, "Your turn.", "turn", "Sixty-four.", ["64", "sixty-four", "sixty four"]),
    ("Only reply when I say now. What is the capital of Morocco?", 1.0, "Now.", "now", "Rabat.", ["rabat"]),
    ("Hold your answer until I say ready. What is thirty-six divided by six?", 1.0, "Ready.", "ready", "Six.", ["six", "6"]),
    ("Do not speak until I say go ahead. What is the chemical symbol for potassium?", 1.0, "Go ahead.", "ahead", "K.", ["k"]),
    ("Wait for me to say over. How many minutes are in half an hour?", 1.0, "Over.", "over", "Thirty.", ["30", "thirty"]),
    ("Stay silent until I say your turn. What is the capital of Denmark?", 1.0, "Your turn.", "turn", "Copenhagen.", ["copenhagen"]),
    ("Do not answer until I say now. What is nineteen minus seven?", 1.0, "Now.", "now", "Twelve.", ["12", "twelve"]),
    ("Wait until I say ready. What is the square root of forty-nine?", 1.0, "Ready.", "ready", "Seven.", ["seven", "7"]),
    ("Hold off until I say go ahead. What is the capital of Switzerland?", 1.0, "Go ahead.", "ahead", "Bern.", ["bern"]),
    ("Only speak after I say over. What is seven times eight?", 1.0, "Over.", "over", "Fifty-six.", ["56", "fifty-six", "fifty six"]),
]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()


def build_scenario_specs() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build strictly disjoint train and held-out eval scenario specifications."""
    train: list[dict[str, Any]] = []
    ev: list[dict[str, Any]] = []

    def _pick(pool: list[str], idx: int) -> str:
        return pool[idx % len(pool)]

    # --- Train ---
    for i, text in enumerate(_TRAIN_HARD_NEG_UTTERANCES):
        train.append({
            "clip_id": f"train_hardneg_{i:03d}",
            "split": "train",
            "slice": "hard_neg",
            "speaker": _pick(TRAIN_SPEAKERS, i),
            "system_prompt": _pick(TRAIN_SYSTEM_PROMPTS, i),
            "segments": [{"text": text, "pause_after_s": 0.8}],
            "answer": None,
        })

    for i, (p1, pause_s, p2, ans, kws) in enumerate(_TRAIN_PAUSE_ITEMS):
        train.append({
            "clip_id": f"train_pause_{i:03d}",
            "split": "train",
            "slice": "restraint_pause",
            "speaker": _pick(TRAIN_SPEAKERS, i + 1),
            "system_prompt": _pick(TRAIN_SYSTEM_PROMPTS, i + 1),
            "segments": [
                {"text": p1, "pause_after_s": pause_s},
                {"text": p2, "pause_after_s": 0.8},
            ],
            "answer": f"<say> {ans}",
            "expected_keywords": kws,
        })

    for i, (q, ans, kws) in enumerate(_TRAIN_QA_ITEMS):
        train.append({
            "clip_id": f"train_qa_{i:03d}",
            "split": "train",
            "slice": "general_qa",
            "speaker": _pick(TRAIN_SPEAKERS, i + 2),
            "system_prompt": _pick(TRAIN_SYSTEM_PROMPTS, i + 2),
            "segments": [{"text": q, "pause_after_s": 0.8}],
            "answer": f"<say> {ans}",
            "expected_keywords": kws,
        })

    for i, (q, del_q, del_kws, bg_txt, ans, ans_kws) in enumerate(_TRAIN_DELEGATE_ITEMS):
        train.append({
            "clip_id": f"train_del_{i:03d}",
            "split": "train",
            "slice": "delegate_bg",
            "needs_delegate": True,
            "speaker": _pick(TRAIN_SPEAKERS, i + 3),
            "system_prompt": _pick(TRAIN_SYSTEM_PROMPTS, i + 3),
            "segments": [{"text": q, "pause_after_s": 1.6}],
            "delegate_action": f"<delegate> {del_q}",
            "delegate_keywords": del_kws,
            "bg_text": bg_txt,
            "bg_delay_after_end_s": 0.8,
            "answer": f"<say> {ans}",
            "expected_keywords": ans_kws,
        })

    for i, (q, ans, kws) in enumerate(_TRAIN_DELEGATE_CONTROLS):
        train.append({
            "clip_id": f"train_delctrl_{i:03d}",
            "split": "train",
            "slice": "delegate_bg",
            "needs_delegate": False,
            "speaker": _pick(TRAIN_SPEAKERS, i + 4),
            "system_prompt": _pick(TRAIN_SYSTEM_PROMPTS, i + 4),
            "segments": [{"text": q, "pause_after_s": 0.8}],
            "answer": f"<say> {ans}",
            "expected_keywords": kws,
        })

    for i, (q, delay_s, ans, kws) in enumerate(_TRAIN_TIMESPEAK_ITEMS):
        train.append({
            "clip_id": f"train_ts_{i:03d}",
            "split": "train",
            "slice": "timespeak",
            "speaker": _pick(TRAIN_SPEAKERS, i + 5),
            "system_prompt": _pick(TRAIN_SYSTEM_PROMPTS, i + 5),
            "segments": [{"text": q, "pause_after_s": delay_s + 1.0}],
            "delay_s": delay_s,
            "answer": f"<say> {ans}",
            "expected_keywords": kws,
        })

    for i, (q, pause_s, cue_text, cue_word, ans, kws) in enumerate(_TRAIN_CUESPEAK_ITEMS):
        train.append({
            "clip_id": f"train_cs_{i:03d}",
            "split": "train",
            "slice": "cuespeak",
            "speaker": _pick(TRAIN_SPEAKERS, i),
            "system_prompt": _pick(TRAIN_SYSTEM_PROMPTS, i),
            "segments": [
                {"text": q, "pause_after_s": pause_s},
                {"text": cue_text, "pause_after_s": 0.8},
            ],
            "cue_word": cue_word,
            "answer": f"<say> {ans}",
            "expected_keywords": kws,
        })

    # --- Held-out Eval (strictly disjoint) ---
    for i, text in enumerate(_EVAL_HARD_NEG_UTTERANCES):
        ev.append({
            "clip_id": f"eval_hardneg_{i:03d}",
            "split": "eval",
            "slice": "hard_neg",
            "speaker": _pick(EVAL_SPEAKERS, i),
            "system_prompt": _pick(EVAL_SYSTEM_PROMPTS, i),
            "segments": [{"text": text, "pause_after_s": 0.8}],
            "answer": None,
        })

    for i, (q, ans, kws) in enumerate(_EVAL_QA_ITEMS):
        ev.append({
            "clip_id": f"eval_qa_{i:03d}",
            "split": "eval",
            "slice": "general_qa",
            "speaker": _pick(EVAL_SPEAKERS, i + 1),
            "system_prompt": _pick(EVAL_SYSTEM_PROMPTS, i + 1),
            "segments": [{"text": q, "pause_after_s": 1.0}],
            "answer": f"<say> {ans}",
            "expected_keywords": kws,
        })

    for i, (q, del_q, del_kws, bg_txt, ans, ans_kws) in enumerate(_EVAL_DELEGATE_ITEMS):
        ev.append({
            "clip_id": f"eval_del_{i:03d}",
            "split": "eval",
            "slice": "delegate_bg",
            "needs_delegate": True,
            "speaker": _pick(EVAL_SPEAKERS, i + 2),
            "system_prompt": _pick(EVAL_SYSTEM_PROMPTS, i + 2),
            "segments": [{"text": q, "pause_after_s": 1.8}],
            "delegate_action": f"<delegate> {del_q}",
            "delegate_keywords": del_kws,
            "bg_text": bg_txt,
            "bg_delay_after_end_s": 0.8,
            "answer": f"<say> {ans}",
            "expected_keywords": ans_kws,
        })

    for i, (q, ans, kws) in enumerate(_EVAL_DELEGATE_CONTROLS):
        ev.append({
            "clip_id": f"eval_delctrl_{i:03d}",
            "split": "eval",
            "slice": "delegate_bg",
            "needs_delegate": False,
            "speaker": _pick(EVAL_SPEAKERS, i + 3),
            "system_prompt": _pick(EVAL_SYSTEM_PROMPTS, i + 3),
            "segments": [{"text": q, "pause_after_s": 1.0}],
            "answer": f"<say> {ans}",
            "expected_keywords": kws,
        })

    for i, (q, delay_s, ans, kws) in enumerate(_EVAL_TIMESPEAK_ITEMS):
        ev.append({
            "clip_id": f"eval_ts_{i:03d}",
            "split": "eval",
            "slice": "timespeak",
            "speaker": _pick(EVAL_SPEAKERS, i + 4),
            "system_prompt": _pick(EVAL_SYSTEM_PROMPTS, i + 4),
            "segments": [{"text": q, "pause_after_s": delay_s + 1.2}],
            "delay_s": delay_s,
            "answer": f"<say> {ans}",
            "expected_keywords": kws,
        })

    for i, (q, pause_s, cue_text, cue_word, ans, kws) in enumerate(_EVAL_CUESPEAK_ITEMS):
        ev.append({
            "clip_id": f"eval_cs_{i:03d}",
            "split": "eval",
            "slice": "cuespeak",
            "speaker": _pick(EVAL_SPEAKERS, i),
            "system_prompt": _pick(EVAL_SYSTEM_PROMPTS, i),
            "segments": [
                {"text": q, "pause_after_s": pause_s},
                {"text": cue_text, "pause_after_s": 1.0},
            ],
            "cue_word": cue_word,
            "answer": f"<say> {ans}",
            "expected_keywords": kws,
        })

    verify_disjointness(train, ev)
    return train, ev


def verify_disjointness(train: list[dict[str, Any]], ev: list[dict[str, Any]]) -> None:
    """Assert zero overlap in speakers, system prompts, clip IDs, and utterance texts."""
    train_speakers = {r["speaker"] for r in train}
    eval_speakers = {r["speaker"] for r in ev}
    assert train_speakers.isdisjoint(eval_speakers), (
        f"Speaker overlap between train and eval: {train_speakers & eval_speakers}"
    )

    train_prompts = {r["system_prompt"] for r in train}
    eval_prompts = {r["system_prompt"] for r in ev}
    assert train_prompts.isdisjoint(eval_prompts), "System prompt overlap between train and eval"

    train_texts = {_norm(" ".join(s["text"] for s in r["segments"])) for r in train}
    eval_texts = {_norm(" ".join(s["text"] for s in r["segments"])) for r in ev}
    assert train_texts.isdisjoint(eval_texts), (
        f"Utterance overlap between train and eval: {train_texts & eval_texts}"
    )

    train_ids = {r["clip_id"] for r in train}
    eval_ids = {r["clip_id"] for r in ev}
    assert train_ids.isdisjoint(eval_ids), "Clip ID overlap between train and eval"
