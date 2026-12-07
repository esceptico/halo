"""Original, offline CC0-1.0 QA bank for halo_audio_v4 (5,000+ unique pairs).

Strictly disjoint from eval_v1, eval_v2/eval_v3, and reused v3 training audio prompts.
All wording is original and released under CC0-1.0.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from functools import lru_cache

from competition.audio_sft import build_dataset_v2 as v2
from competition.audio_sft import qa_bank_v3 as v3_bank

# ---------------------------------------------------------------------------
# 1. Comparisons: "What's the difference between X and Y?"
# ---------------------------------------------------------------------------
_COMPARISONS = """
weather|climate|Weather is short-term conditions over hours or days; climate is the long-term average over decades.
a fruit|a vegetable in botany|Botanically a fruit develops from a flower and holds seeds; vegetables are other edible plant parts like roots or leaves.
baking soda|baking powder|Baking soda needs an acid to react; baking powder already includes an acid so it activates with moisture and heat.
broth|stock|Stock is usually simmered with bones for body and gelatin; broth is typically seasoned and made mainly with meat or vegetables.
sauteing|stir-frying|Both cook food quickly in a little oil, though stir-frying uses higher heat and constant tossing, often in a wok.
simmering|boiling|Boiling has vigorous rolling bubbles at the boiling point; simmering has gentle small bubbles just below it.
espresso|drip coffee|Espresso forces hot water through finely ground coffee under high pressure; drip coffee lets gravity pull water through coarser grounds.
all-purpose flour|bread flour|Bread flour has higher protein content, which builds more gluten and gives a chewier crumb.
salted butter|unsalted butter|Unsalted butter lets you control the exact salt level in a recipe, while salted butter adds seasoning and lasts slightly longer.
cider|apple juice|Apple juice is usually filtered and clear; fresh cider is typically unfiltered and cloudier with a sharper flavor.
RAM|ROM|RAM is temporary working memory that clears when power is off; ROM stores permanent data that stays without power.
HTTP|HTTPS|HTTPS adds encryption over TLS so traffic between your browser and the server cannot easily be read or altered in transit.
TCP|UDP|TCP checks delivery and keeps packets in order; UDP sends packets faster without guaranteeing they arrive or stay ordered.
a compiler|an interpreter|A compiler translates the whole program ahead of time; an interpreter executes instructions line by line as it runs.
a process|a thread|A process has its own isolated memory space; threads share memory inside the same process.
a stack|a queue|A stack is last-in, first-out like a pile of plates; a queue is first-in, first-out like a checkout line.
a list|a set in Python|A list keeps order and allows duplicates; a set stores unique items with fast membership checks.
authentication|authorization|Authentication verifies who you are; authorization decides what you are allowed to do.
encryption|hashing|Encryption is reversible with a key; hashing is a one-way fingerprint meant for verification, not recovery.
a library|a framework|Your code calls into a library when you need it; a framework calls your code at hooks it controls.
a comet|an asteroid|Asteroids are mostly rock and metal; comets contain lots of ice and dust that form a glowing tail near the Sun.
a meteor|a meteorite|A meteor is the streak of light in the sky; a meteorite is the piece that survives and lands on the ground.
a solar eclipse|a lunar eclipse|In a solar eclipse the Moon blocks the Sun; in a lunar eclipse Earth's shadow falls across the Moon.
rotation|revolution in astronomy|Rotation is spinning on an axis, which makes day and night; revolution is orbiting another body, which makes a year.
magma|lava|Magma is molten rock underground; once it erupts onto the surface, it is called lava.
stalactites|stalagmites|Stalactites hang down from a cave ceiling; stalagmites grow upward from the cave floor.
alligators|crocodiles|Alligators usually have wider U-shaped snouts and prefer freshwater; crocodiles have narrower V-shaped snouts and tolerate saltwater better.
frogs|toads|Frogs generally have smooth moist skin and longer jumping legs; toads usually have drier bumpy skin and shorter legs.
moths|butterflies|Butterflies are mostly active by day with clubbed antennae; moths are often nocturnal with feathery or straight antennae.
spiders|insects|Insects have six legs and three body segments; spiders are arachnids with eight legs and two main body parts.
venomous|poisonous|Venom is injected through a bite or sting; poison is absorbed, inhaled, or eaten.
arteries|veins|Arteries carry blood away from the heart; veins carry blood back toward the heart.
tendons|ligaments|Tendons connect muscle to bone; ligaments connect bone to bone across a joint.
bacteria|viruses|Bacteria are living single-celled organisms that can reproduce on their own; viruses need a host cell to copy themselves.
a sprain|a strain|A sprain stretches or tears a ligament; a strain injures a muscle or tendon.
aerobic|anaerobic exercise|Aerobic exercise uses steady oxygen over longer efforts like jogging; anaerobic uses short intense bursts like sprinting.
empathy|sympathy|Sympathy feels care or concern for someone; empathy means imagining and sharing what they are experiencing.
affect|effect in common usage|Affect is usually a verb meaning to influence; effect is usually a noun meaning the result.
infer|imply|A speaker or writer implies a hint; the listener or reader infers the conclusion.
continual|continuous|Continuous means uninterrupted without a break; continual means happening repeatedly over time.
farther|further|Farther usually refers to physical distance; further often refers to metaphorical degree or extent.
fewer|less|Fewer is used for countable items like apples; less is used for uncountable amounts like water or time.
its with no apostrophe|it's with an apostrophe|It's with an apostrophe means it is or it has; its without one shows possession.
a biography|an autobiography|A biography is written about someone by another person; an autobiography is written by the person themselves.
fiction|nonfiction|Fiction comes from imagination; nonfiction aims to describe real people, facts, or events.
a debit card|a credit card|A debit card pulls money straight from your checking account; a credit card borrows funds you pay back later.
gross income|net income|Gross income is total pay before deductions; net income is what you actually take home after taxes and withholdings.
inflation|deflation|Inflation is a general rise in prices over time; deflation is a general fall in prices.
a stock|a bond|A stock represents partial ownership in a company; a bond is a loan you make to a company or government for interest.
a patent|a copyright|Patents protect functional inventions; copyrights protect creative expression like books, music, and code.
a trademark|a copyright|Trademarks protect brand names and logos that identify a source; copyrights protect original creative works.
a leasehold|a freehold|Freehold means you own the property and land outright; leasehold gives you the right to use it for a set term.
a bay|a peninsula|A bay is water indented into land; a peninsula is land jutting out into water.
a sea|an ocean|Oceans are the vast main bodies of salt water; seas are smaller and usually partly enclosed by land.
latitude|longitude|Latitude measures distance north or south of the equator; longitude measures distance east or west of the prime meridian.
a delta|an estuary|A delta is a landform built by river sediment at its mouth; an estuary is where river freshwater mixes with ocean tides.
a glacier|an iceberg|A glacier is a slow-moving river of ice on land; an iceberg is a chunk that broke off and floats in water.
a hurricane|a tornado|Hurricanes are massive ocean-born storm systems spanning hundreds of miles; tornadoes are compact, violent funnels over land.
fog|mist|Both are tiny water droplets near the ground, but fog is denser and cuts visibility further than mist.
sleet|hail|Sleet is tiny ice pellets formed when rain refreezes near the ground; hail forms in thunderstorm updrafts and can grow much larger.
a violin|a viola|A viola is slightly larger than a violin and plays a fifth lower with a warmer, deeper tone.
a flute|a clarinet|A flute produces sound by blowing across an open hole without a reed; a clarinet uses a single wooden reed.
major|minor chords|Major chords generally sound bright and resolved; minor chords lower the third note and sound darker or more pensive.
tempo|rhythm|Tempo is the overall speed of the beat; rhythm is the pattern of long and short sounds over that beat.
a fresco|an oil painting|A fresco bonds pigment directly into wet plaster; oil painting suspends pigment in slow-drying oil on canvas or panel.
a sketch|a blueprint|A sketch is a rough freehand drawing; a blueprint is a precise scaled technical plan for building.
porcelain|earthenware|Porcelain is fired at higher heat until dense and translucent; earthenware is fired lower and stays more porous.
hardwood|softwood|Hardwood comes from broad-leaved deciduous trees; softwood comes from cone-bearing evergreens like pine.
a bolt|a screw|A bolt usually fastens with a nut through a hole; a screw cuts its own threads directly into the material.
voltage|current|Voltage is the electrical push between two points; current is the actual rate of charge flowing through the circuit.
AC|DC power|Direct current flows steadily in one direction; alternating current reverses direction back and forth many times per second.
mass|weight|Mass is the amount of matter in an object everywhere; weight is the gravitational force pulling on that mass.
speed|velocity|Speed is how fast something moves; velocity includes both speed and direction.
conduction|convection|Conduction transfers heat through direct contact; convection moves heat through circulating fluids like air or water.
reflection|refraction|Reflection bounces light off a surface; refraction bends light as it passes into a medium with a different speed.
an acid|a base|Acids donate hydrogen ions and sit below seven on the pH scale; bases accept them and sit above seven.
an atom|a molecule|An atom is a single unit of an element; a molecule is two or more atoms bonded together.
an element|a compound|An element consists of one type of atom; a compound chemically combines two or more different elements.
fission|fusion|Fission splits a heavy atomic nucleus apart; fusion combines light nuclei together into a heavier one.
mitosis|meiosis|Mitosis divides a cell into two identical copies for growth; meiosis produces four reproductive cells with half the chromosomes.
DNA|RNA|DNA is the double-stranded long-term genetic archive; RNA is usually single-stranded and helps turn that code into proteins.
deciduous|evergreen trees|Deciduous trees shed their leaves seasonally; evergreens keep green foliage year-round.
annual|perennial plants|Annuals complete their life cycle in one growing season; perennials come back year after year.
compost|mulch|Compost is decomposed organic matter mixed into soil for nutrients; mulch is a surface layer that holds moisture and blocks weeds.
a marathon|a half marathon|A marathon is twenty-six point two miles; a half marathon is thirteen point one miles.
tennis|badminton|Tennis uses a bouncy ball over a low net; badminton uses a feathered shuttlecock over a higher net.
chess|checkers|Checkers uses uniform pieces moving diagonally; chess has six piece types with distinct moves aimed at checkmating the king.
snorkeling|scuba diving|Snorkeling stays near the surface breathing through a tube; scuba diving uses compressed air tanks to explore deeper underwater.
kayaking|canoeing|A kayak usually uses a double-bladed paddle while sitting low; a canoe uses a single-bladed paddle and has an open hull.
a hostel|a hotel|Hotels offer private rooms and fuller amenities; hostels are budget stays that often feature shared dorms and communal kitchens.
a visa|a passport|A passport is issued by your home country to prove identity and citizenship; a visa is permission from another country to enter.
a layover|a nonstop flight|A nonstop flight goes straight from origin to destination; a layover stops at an intermediate airport along the way.
"""

# ---------------------------------------------------------------------------
# 2. World Geography: Country | Capital | Continent | Currency | Famous Feature
# ---------------------------------------------------------------------------
_COUNTRIES = """
Argentina|Buenos Aires|South America|the Argentine peso|Patagonia
Australia|Canberra|Oceania|the Australian dollar|the Great Barrier Reef
Austria|Vienna|Europe|the euro|the Austrian Alps
Belgium|Brussels|Europe|the euro|the Grand Place
Bolivia|Sucre and La Paz|South America|the boliviano|Salar de Uyuni
Brazil|Brasilia|South America|the Brazilian real|the Amazon rainforest
Bulgaria|Sofia|Europe|the Bulgarian lev|the Rila Monastery
Cambodia|Phnom Penh|Asia|the Cambodian riel|Angkor Wat
Canada|Ottawa|North America|the Canadian dollar|Banff National Park
Chile|Santiago|South America|the Chilean peso|the Atacama Desert
China|Beijing|Asia|the renminbi|the Great Wall
Colombia|Bogota|South America|the Colombian peso|Cartagena's walled city
Costa Rica|San Jose|North America|the Costa Rican colon|Arenal Volcano
Croatia|Zagreb|Europe|the euro|Dubrovnik's old town
Cuba|Havana|North America|the Cuban peso|Old Havana
Czechia|Prague|Europe|the Czech koruna|Charles Bridge
Denmark|Copenhagen|Europe|the Danish krone|Tivoli Gardens
Ecuador|Quito|South America|the US dollar|the Galapagos Islands
Egypt|Cairo|Africa|the Egyptian pound|the Pyramids of Giza
Estonia|Tallinn|Europe|the euro|Tallinn's medieval old town
Ethiopia|Addis Ababa|Africa|the Ethiopian birr|the rock-hewn churches of Lalibela
Finland|Helsinki|Europe|the euro|Lapland's northern lights
France|Paris|Europe|the euro|the Eiffel Tower
Georgia|Tbilisi|Europe and Asia|the Georgian lari|the Caucasus Mountains
Germany|Berlin|Europe|the euro|Neuschwanstein Castle
Ghana|Accra|Africa|the Ghanaian cedi|Cape Coast Castle
Greece|Athens|Europe|the euro|the Acropolis
Guatemala|Guatemala City|North America|the quetzal|Tikal
Hungary|Budapest|Europe|the Hungarian forint|the Parliament Building on the Danube
Iceland|Reykjavik|Europe|the Icelandic krona|the Blue Lagoon
India|New Delhi|Asia|the Indian rupee|the Taj Mahal
Indonesia|Jakarta|Asia|the Indonesian rupiah|Borobudur
Ireland|Dublin|Europe|the euro|the Cliffs of Moher
Israel|Jerusalem|Asia|the Israeli new shekel|Masada
Italy|Rome|Europe|the euro|the Colosseum
Jamaica|Kingston|North America|the Jamaican dollar|the Blue Mountains
Japan|Tokyo|Asia|the Japanese yen|Mount Fuji
Jordan|Amman|Asia|the Jordanian dinar|Petra
Kazakhstan|Astana|Asia|the tenge|Charyn Canyon
Kenya|Nairobi|Africa|the Kenyan shilling|the Maasai Mara
Laos|Vientiane|Asia|the Lao kip|Luang Prabang
Latvia|Riga|Europe|the euro|Riga's Art Nouveau district
Lithuania|Vilnius|Europe|the euro|Trakai Island Castle
Luxembourg|Luxembourg City|Europe|the euro|the Bock Casemates
Madagascar|Antananarivo|Africa|the Malagasy ariary|the Avenue of the Baobabs
Malaysia|Kuala Lumpur|Asia|the Malaysian ringgit|the Petronas Towers
Malta|Valletta|Europe|the euro|the megalithic temples of Malta
Mexico|Mexico City|North America|the Mexican peso|Chichen Itza
Mongolia|Ulaanbaatar|Asia|the tugrik|the Gobi Desert
Morocco|Rabat|Africa|the Moroccan dirham|the Atlas Mountains
Namibia|Windhoek|Africa|the Namibian dollar|Sossusvlei's red dunes
Nepal|Kathmandu|Asia|the Nepalese rupee|Mount Everest
Netherlands|Amsterdam|Europe|the euro|the Kinderdijk windmills
New Zealand|Wellington|Oceania|the New Zealand dollar|Milford Sound
Nigeria|Abuja|Africa|the Nigerian naira|Zuma Rock
Norway|Oslo|Europe|the Norwegian krone|the Geirangerfjord
Oman|Muscat|Asia|the Omani rial|Wahiba Sands
Pakistan|Islamabad|Asia|the Pakistani rupee|K2 in the Karakoram
Panama|Panama City|North America|the balboa and US dollar|the Panama Canal
Peru|Lima|South America|the Peruvian sol|Machu Picchu
Philippines|Manila|Asia|the Philippine peso|the Chocolate Hills
Poland|Warsaw|Europe|the Polish zloty|Krakow's main square
Portugal|Lisbon|Europe|the euro|the Douro Valley
Qatar|Doha|Asia|the Qatari riyal|the Museum of Islamic Art
Romania|Bucharest|Europe|the Romanian leu|Bran Castle
Rwanda|Kigali|Africa|the Rwandan franc|Volcanoes National Park
Saudi Arabia|Riyadh|Asia|the Saudi riyal|AlUla
Senegal|Dakar|Africa|the West African CFA franc|Lake Retba
Serbia|Belgrade|Europe|the Serbian dinar|Kalemegdan Fortress
Singapore|Singapore|Asia|the Singapore dollar|Gardens by the Bay
Slovakia|Bratislava|Europe|the euro|the High Tatras
Slovenia|Ljubljana|Europe|the euro|Lake Bled
South Africa|Pretoria, Cape Town, and Bloemfontein|Africa|the South African rand|Table Mountain
South Korea|Seoul|Asia|the South Korean won|Gyeongbokgung Palace
Spain|Madrid|Europe|the euro|the Alhambra
Sri Lanka|Sri Jayawardenepura Kotte and Colombo|Asia|the Sri Lankan rupee|Sigiriya
Sweden|Stockholm|Europe|the Swedish krona|the Stockholm archipelago
Switzerland|Bern|Europe|the Swiss franc|the Matterhorn
Tanzania|Dodoma|Africa|the Tanzanian shilling|Mount Kilimanjaro
Thailand|Bangkok|Asia|the Thai baht|the Grand Palace
Tunisia|Tunis|Africa|the Tunisian dinar|the ruins of Carthage
Turkey|Ankara|Europe and Asia|the Turkish lira|Cappadocia
Uganda|Kampala|Africa|the Ugandan shilling|Bwindi Impenetrable Forest
Ukraine|Kyiv|Europe|the hryvnia|Saint Sophia Cathedral
United Arab Emirates|Abu Dhabi|Asia|the UAE dirham|the Burj Khalifa
United Kingdom|London|Europe|the British pound|Stonehenge
United States|Washington, D.C.|North America|the US dollar|the Grand Canyon
Uruguay|Montevideo|South America|the Uruguayan peso|Colonia del Sacramento
Uzbekistan|Tashkent|Asia|the Uzbek som|Samarkand's Registan
Vietnam|Hanoi|Asia|the Vietnamese dong|Ha Long Bay
Zambia|Lusaka|Africa|the Zambian kwacha|Victoria Falls
Zimbabwe|Harare|Africa|the Zimbabwe gold|Great Zimbabwe
Armenia|Yerevan|Europe and Asia|the Armenian dram|Tatev Monastery
"""

# ---------------------------------------------------------------------------
# 3. Science, Nature, Body, Tech, History, Arts, Practical Knowledge
# ---------------------------------------------------------------------------
_KNOWLEDGE_QA = """
How many bones are in an adult human body?|An adult human body has two hundred and six bones.
Which organ produces insulin in the human body?|The pancreas produces insulin.
What is the largest organ of the human body?|The skin is the largest organ.
Which blood cells carry oxygen around the body?|Red blood cells carry oxygen using hemoglobin.
What part of the brain controls balance and coordination?|The cerebellum coordinates balance and smooth movement.
How many chambers does a human heart have?|A human heart has four chambers: two atria and two ventricles.
What gas do plants absorb from the air for photosynthesis?|Plants absorb carbon dioxide.
What pigment makes most plant leaves green?|Chlorophyll gives leaves their green color.
Which planet is closest to the Sun?|Mercury is the closest planet to the Sun.
Which planet is known for its prominent icy ring system?|Saturn is famous for its bright rings.
What is the largest planet in our solar system?|Jupiter is the largest planet in our solar system.
Which planet has the hottest average surface temperature?|Venus is the hottest because of its thick greenhouse atmosphere.
How long does it take sunlight to reach Earth?|Sunlight takes about eight minutes and twenty seconds to reach Earth.
What is the name of the galaxy we live in?|We live in the Milky Way galaxy.
What force keeps the planets in orbit around the Sun?|Gravity keeps the planets in orbit.
What is the hardest naturally occurring mineral on the Mohs scale?|Diamond is the hardest at ten on the Mohs scale.
What is the most abundant gas in Earth's atmosphere?|Nitrogen makes up about seventy-eight percent of Earth's atmosphere.
What layer of the atmosphere absorbs most ultraviolet radiation?|The ozone layer in the stratosphere absorbs most UV light.
At what temperature in Celsius does pure water boil at sea level?|Pure water boils at one hundred degrees Celsius at sea level.
What is absolute zero on the Celsius scale?|Absolute zero is about minus two hundred seventy-three point one five degrees Celsius.
What is the chemical formula for table salt?|Table salt is sodium chloride, written NaCl.
What is the chemical symbol for gold?|The symbol for gold is Au.
What is the chemical symbol for silver?|The symbol for silver is Ag.
What is the chemical symbol for iron?|The symbol for iron is Fe.
What is the chemical symbol for potassium?|The symbol for potassium is K.
What is the chemical symbol for sodium?|The symbol for sodium is Na.
What is the chemical symbol for mercury?|The symbol for mercury is Hg.
What is the chemical symbol for lead?|The symbol for lead is Pb.
What is the chemical symbol for tin?|The symbol for tin is Sn.
What is the chemical symbol for tungsten?|The symbol for tungsten is W.
Which metal is liquid at room temperature?|Mercury is liquid at standard room temperature.
What do you call a substance that speeds up a chemical reaction without being used up?|That is a catalyst.
What is the pH of pure neutral water at room temperature?|Pure neutral water has a pH of seven.
What type of rock is formed from cooled magma or lava?|Igneous rock forms when molten rock cools and solidifies.
What type of rock is formed from compressed layers of sediment?|Sedimentary rock forms from compacted sediment layers.
What scale is commonly used to describe earthquake magnitude?|Seismologists use the moment magnitude scale, which replaced the older Richter scale.
What instrument measures atmospheric pressure?|A barometer measures atmospheric pressure.
What instrument measures wind speed?|An anemometer measures wind speed.
What instrument measures humidity in the air?|A hygrometer measures humidity.
What is the fastest land animal?|The cheetah is the fastest land animal.
What is the largest mammal on Earth?|The blue whale is the largest mammal ever known.
Which bird is famous for being able to fly backward?|Hummingbirds can hover and fly backward.
How many hearts does an octopus have?|An octopus has three hearts.
What is a group of lions called?|A group of lions is called a pride.
What is a group of wolves called?|A group of wolves is called a pack.
What is a group of crows called?|A group of crows is called a murder.
What is a group of whales or dolphins called?|They are called a pod.
Which mammal is capable of true sustained flight?|Bats are the only mammals capable of true sustained flight.
What do koalas mainly eat?|Koalas eat eucalyptus leaves almost exclusively.
How do dolphins locate objects underwater in low visibility?|They use echolocation by emitting clicks and listening for echoes.
Why do flamingos look pink?|Their pink color comes from carotenoid pigments in the algae and shrimp they eat.
What is the longest river in South America?|The Amazon River is the longest in South America.
What is the largest hot desert in the world?|The Sahara is the largest hot desert.
What is the deepest known point in Earth's oceans?|Challenger Deep in the Mariana Trench is the deepest known point.
Which ocean is the largest by area?|The Pacific Ocean is the largest.
Which mountain range separates Europe from Asia in Russia?|The Ural Mountains form much of that boundary.
What strait separates Europe from Africa between Spain and Morocco?|The Strait of Gibraltar separates them.
What is the smallest continent by land area?|Australia is the smallest continent by land area.
Which river flows through Cairo?|The Nile flows through Cairo.
Which river flows through Paris?|The Seine flows through Paris.
Which river flows through London?|The Thames flows through London.
Which river flows through Vienna and Budapest?|The Danube flows through both Vienna and Budapest.
Who wrote the play Hamlet?|William Shakespeare wrote Hamlet.
Who wrote Pride and Prejudice?|Jane Austen wrote Pride and Prejudice.
Who wrote One Hundred Years of Solitude?|Gabriel Garcia Marquez wrote it.
Who wrote Frankenstein?|Mary Shelley wrote Frankenstein.
Who wrote the Odyssey?|The Odyssey is attributed to Homer.
Who painted the Mona Lisa?|Leonardo da Vinci painted the Mona Lisa.
Who painted Starry Night?|Vincent van Gogh painted Starry Night.
Who painted Guernica?|Pablo Picasso painted Guernica.
Who sculpted the marble statue of David in Florence?|Michelangelo sculpted David.
Who composed the Four Seasons?|Antonio Vivaldi composed the Four Seasons.
Who composed the Ninth Symphony with Ode to Joy?|Ludwig van Beethoven composed it.
Who composed the Magic Flute?|Wolfgang Amadeus Mozart composed the Magic Flute.
In what year did the first Apollo moon landing happen?|Apollo eleven landed on the Moon in nineteen sixty-nine.
In what year did World War Two end?|World War Two ended in nineteen forty-five.
In what year did the Berlin Wall fall?|The Berlin Wall fell in nineteen eighty-nine.
Who developed the theory of general relativity?|Albert Einstein developed general relativity.
Who is credited with discovering penicillin?|Alexander Fleming discovered penicillin in nineteen twenty-eight.
Who proposed evolution by natural selection in On the Origin of Species?|Charles Darwin published it in eighteen fifty-nine.
Who was the first person to win two Nobel Prizes in different sciences?|Marie Curie won in both physics and chemistry.
Who invented the movable-type printing press in Europe?|Johannes Gutenberg developed it in the fifteenth century.
What ancient civilization built Machu Picchu?|The Inca Empire built Machu Picchu.
What ancient writing system used wedge-shaped marks on clay tablets?|Cuneiform used wedge-shaped marks on clay.
What ancient Egyptian script used pictorial symbols?|Hieroglyphics used pictorial symbols.
What does CPU stand for in computing?|CPU stands for Central Processing Unit.
What does GPU stand for in computing?|GPU stands for Graphics Processing Unit.
What does DNS stand for on the internet?|DNS stands for Domain Name System.
What does API stand for in software?|API stands for Application Programming Interface.
What does SQL stand for in databases?|SQL stands for Structured Query Language.
What does HTML stand for on the web?|HTML stands for HyperText Markup Language.
What does CSS stand for in web design?|CSS stands for Cascading Style Sheets.
What does URL stand for?|URL stands for Uniform Resource Locator.
What does PDF stand for?|PDF stands for Portable Document Format.
What does USB stand for?|USB stands for Universal Serial Bus.
What does VPN stand for?|VPN stands for Virtual Private Network.
What does SSH stand for in networking?|SSH stands for Secure Shell.
What does JSON stand for?|JSON stands for JavaScript Object Notation.
What does YAML stand for?|YAML stands for YAML Ain't Markup Language.
What does RGB stand for in digital color?|RGB stands for Red, Green, and Blue.
What does CMYK stand for in printing?|CMYK stands for Cyan, Magenta, Yellow, and Key, which is black.
What does FPS stand for in video and gaming?|FPS stands for frames per second.
How many bits are in a byte?|There are eight bits in a byte.
What is the binary representation of the decimal number five?|Five in binary is one zero one.
What is the binary representation of the decimal number ten?|Ten in binary is one zero one zero.
What does git status show you?|It shows your current branch, staged changes, modified files, and untracked files.
What does git diff show you?|It shows line-by-line changes that have not been staged yet.
Why use an index in a database table?|An index speeds up lookups and filtering without scanning every single row.
What is a race condition in software?|It is a bug where the outcome depends on the unpredictable timing of concurrent operations.
What is idempotency in an API?|An operation is idempotent if running it multiple times produces the same final state as running it once.
What is a memory leak in a program?|It happens when a program keeps allocating memory it no longer needs without freeing it.
What is caching used for in computing?|Caching stores frequently used results nearby so future requests finish much faster.
What is rate limiting on a web service?|It caps how many requests a client can make in a time window to protect stability.
Why do sourdough starters need regular feeding?|Fresh flour and water replenish nutrients for the wild yeast and lactic acid bacteria.
What does blooming spices in warm oil do?|Warm oil releases fat-soluble aroma compounds so the spices taste fuller and rounder.
Why preheat a cast-iron skillet before searing steak?|A thoroughly hot pan browns the surface quickly before the inside overcooks.
What is the Maillard reaction in cooking?|It is a chemical reaction between amino acids and sugars that creates browned crust and savory flavor.
Why add a pinch of salt to sweet baked goods?|A little salt sharpens sweetness and rounds out flat flavors.
Why does kneading dough make bread chewier?|Kneading aligns and stretches gluten proteins into an elastic network that traps gas.
What is tempering chocolate?|Tempering carefully melts and cools chocolate so its cocoa butter sets glossy and crisp.
Why rinse rice before cooking it?|Rinsing washes off loose surface starch so the grains cook up fluffier and less gummy.
How can you tell if an egg is still fresh using water?|A fresh egg sinks and lies flat; an older egg stands up or floats because its air pocket grew.
Why should you avoid crowding mushrooms in a skillet?|Crowding traps steam so they turn soggy instead of browning nicely.
What is a mirepoix in French cooking?|It is a flavor base of diced onions, carrots, and celery cooked gently in fat.
What is soffritto in Italian cooking?|It is a sautéed aromatic base, usually onion, carrot, and celery, often with garlic or herbs.
Why let coffee bloom for thirty seconds in a pour-over?|Hot water releases trapped carbon dioxide so the rest of the brew extracts evenly.
What is the difference between a rolling pin with handles and a French rolling pin?|A tapered French pin lets you feel dough thickness directly and pivot easily while rolling.
Why wipe a wooden cutting board dry after washing instead of soaking it?|Soaking makes wood swell and warp, which can crack the board over time.
How do you stop a cutting board from sliding on a counter?|Put a damp dish towel or thin silicone mat underneath it.
Why should you ventilate a bathroom after a hot shower?|Moving humid air out prevents condensation and keeps mold from growing.
What should you check first if a lamp suddenly stops working?|Check the bulb, the outlet, and whether the circuit breaker tripped.
Why bleed a hot-water radiator if the top feels cold?|Trapped air blocks hot water from filling the top, and bleeding lets the air escape.
What does a circuit breaker do in a home?|It automatically cuts power when current gets too high, preventing overheated wires.
Why rotate car tires regularly?|Front and rear tires wear differently, so rotating them evens out tread life.
What does tire pressure affect besides safety?|Low pressure increases rolling resistance, hurts fuel economy, and wears the edges faster.
Why check tire pressure when the tires are cold?|Driving heats the air inside and raises the reading above the true baseline.
What does a HEPA filter capture?|It traps very fine airborne particles like dust, pollen, and smoke.
Why keep lithium-ion batteries away from extreme heat?|High heat speeds up chemical aging and permanently reduces battery capacity.
What is the two-minute rule in productivity?|If a small task takes under two minutes, do it right away instead of adding it to a list.
What is the Pomodoro technique?|It alternates focused twenty-five-minute work blocks with short five-minute breaks.
Why write a clear subject line in an email?|It lets the recipient see the topic and priority at a glance and find it later.
What is spaced repetition in studying?|It schedules reviews right before you would forget, which strengthens long-term memory.
Why is active recall more effective than rereading notes?|Pulling an answer from memory strengthens retrieval paths far more than passive review.
What is the purpose of a warmup before exercise?|It raises heart rate and muscle temperature gradually, improving mobility and lowering injury risk.
Why is stretching often saved for after a workout?|Static stretching works best when muscles are already warm and relaxed afterward.
How many players are on a soccer team on the field at once?|Each team has eleven players on the field, including the goalkeeper.
How many players are on a basketball team on the court at once?|Each team has five players on the court.
How many rings are on the Olympic flag?|There are five interlocking rings on the Olympic flag.
How many squares are on a standard chessboard?|A standard chessboard has sixty-four squares.
How many cards are in a standard deck without jokers?|A standard deck has fifty-two cards.
How many sides does a hexagon have?|A hexagon has six sides.
How many sides does an octagon have?|An octagon has eight sides.
How many degrees are in the interior angles of a triangle?|The interior angles of a triangle always add up to one hundred eighty degrees.
How many degrees are in a full circle?|A full circle has three hundred sixty degrees.
What is the sum of the interior angles of a quadrilateral?|A four-sided polygon's interior angles add up to three hundred sixty degrees.
What is the only even prime number?|Two is the only even prime number.
Is zero an even number?|Yes, zero is even because it divides evenly by two with no remainder.
What is a prime number?|It is a whole number greater than one whose only whole-number divisors are one and itself.
What is the square root of one hundred forty-four?|The square root of one hundred forty-four is twelve.
What is the square root of eighty-one?|The square root of eighty-one is nine.
What is the square root of sixty-four?|The square root of sixty-four is eight.
What is the square root of one hundred sixty-nine?|The square root of one hundred sixty-nine is thirteen.
What is the square root of two hundred twenty-five?|The square root of two hundred twenty-five is fifteen.
How many seconds are in an hour?|There are three thousand six hundred seconds in an hour.
How many minutes are in a day?|There are one thousand four hundred forty minutes in a day.
How many days are in a leap year?|A leap year has three hundred sixty-six days.
Which month gets the extra day in a leap year?|February gets a twenty-ninth day in a leap year.
How many centimeters are in a meter?|There are one hundred centimeters in a meter.
How many millimeters are in a centimeter?|There are ten millimeters in a centimeter.
How many grams are in a kilogram?|There are one thousand grams in a kilogram.
How many meters are in a kilometer?|There are one thousand meters in a kilometer.
How many inches are in a foot?|There are twelve inches in a foot.
How many feet are in a yard?|There are three feet in a yard.
How many ounces are in a pound?|There are sixteen ounces in a pound.
How many tablespoons are in a cup in US cooking?|There are sixteen tablespoons in a US cup.
How many teaspoons are in a tablespoon?|There are three teaspoons in a tablespoon.
"""

# ---------------------------------------------------------------------------
# 4. Vocabulary, Idioms, and Foreign Phrases
# ---------------------------------------------------------------------------
_VOCAB = """
ephemeral|lasting for a very short time|Cherry blossoms are ephemeral, fading within a week or two.
ubiquitous|seeming to appear everywhere at once|Smartphones have become ubiquitous in everyday life.
pragmatic|focused on practical results rather than theory alone|She took a pragmatic approach and fixed the bottleneck first.
ambiguous|open to more than one interpretation|The wording was ambiguous, so we asked them to clarify the deadline.
concise|brief and clear without extra words|Keep the summary concise so everyone can read it in a minute.
resilient|able to recover quickly from setbacks|Local shops proved resilient after the storm passed.
meticulous|very careful and precise about small details|He kept meticulous notes on every experiment.
candid|honest and direct without hiding the truth|I appreciated her candid feedback on the first draft.
eloquent|fluent, clear, and persuasive in speech or writing|He gave an eloquent toast that moved the whole room.
frugal|careful and sparing with money or resources|Being frugal with rent let them save for a workshop.
gregarious|fond of company and naturally sociable|My gregarious neighbor knows everyone on the block.
lucid|clear and easy to understand|Her explanation of the algorithm was remarkably lucid.
mundane|ordinary and unremarkable in daily life|Even mundane chores go faster with good music.
novel|new, fresh, and unlike what came before|They proposed a novel way to cool the server rack.
obsolete|out of date and no longer in general use|Floppy disks became obsolete once flash drives took over.
plausible|reasonable and believable on the surface|His theory sounded plausible until we checked the logs.
quaint|charmingly old-fashioned or unusual|We stayed in a quaint inn beside the harbor.
robust|strong, sturdy, and able to handle stress|We need a robust parser that handles messy input.
skeptical|inclined to doubt until seeing solid proof|I am skeptical of any claim that sounds too easy.
tacit|understood or implied without being spoken aloud|There was a tacit agreement not to schedule Friday meetings.
versatile|able to adapt to many different tasks|A Dutch oven is one of the most versatile pots you can own.
wary|cautious and alert to possible danger or trouble|She was wary of clicking an unfamiliar link.
zealous|filled with intense enthusiasm or devotion|He is a zealous fan who never misses a match.
alleviate|to make pain or a problem less severe|Stretching helped alleviate the stiffness in my shoulders.
bolster|to support, strengthen, or prop up|Fresh evidence helped bolster her argument.
corroborate|to confirm or back up with independent evidence|Two witnesses corroborated the driver's account.
deprecate|to mark a feature as outdated and discouraged|They plan to deprecate the old endpoint next quarter.
elucidate|to make something complicated clear and plain|A quick diagram can elucidate the whole workflow.
fluctuate|to rise and fall irregularly over time|Flight prices fluctuate wildly depending on the week.
galvanize|to shock or inspire someone into taking action|The deadline galvanized the team into finishing early.
hamper|to slow down or get in the way of progress|Heavy rain hampered the outdoor setup.
impede|to obstruct or delay movement or progress|Missing permissions will impede the rollout.
juxtapose|to place two things side by side for contrast|The exhibit juxtaposes old maps with satellite photos.
mitigate|to reduce the harm or severity of something|Good backups mitigate the risk of hardware failure.
nuance|a subtle shade of difference in meaning or tone|Translation often loses the nuance of a local joke.
ostensible|stated or appearing to be true, though not necessarily so|The ostensible reason was maintenance, though traffic was down.
pervasive|spreading widely throughout an area or group|A pervasive smell of fresh bread filled the street.
redundant|no longer needed because something else duplicates it|We cut two redundant paragraphs to tighten the memo.
scrutinize|to examine something closely and thoroughly|Auditors scrutinize every expense receipt.
tentative|not yet final or completely settled|We have a tentative booking for Thursday at seven.
unanimous|fully agreed upon by everyone involved|The vote to move the picnic indoors was unanimous.
viable|capable of working successfully in practice|Solar panels are now a viable option for most roofs.
whimsical|playfully quaint, fanciful, or unpredictable|The bookstore had a whimsical spiral staircase.
arbitrary|based on random choice rather than a clear reason|The cutoff date felt arbitrary until they explained the billing cycle.
benign|gentle, kindly, or not harmful|The doctor confirmed the mole was completely benign.
coherent|logical, consistent, and hanging together well|After editing, the report finally told a coherent story.
diligent|steady, careful, and hardworking in effort|Diligent practice paid off during the recital.
erratic|uneven, irregular, or hard to predict|The old thermostat gave erratic readings all winter.
feasible|possible and practical to accomplish|Shipping a small prototype this week is completely feasible.
implicit|suggested or built in without being stated outright|Trust was implicit in how they divided the work.
"""

_IDIOMS = """
bite the bullet|accept an unpleasant task and get it over with
break the ice|ease tension and get conversation started in a new group
cut corners|do something cheaply or carelessly to save time or money
hit the nail on the head|describe or identify something with complete accuracy
under the weather|feeling slightly unwell or run down
once in a blue moon|happening very rarely
piece of cake|something very easy to do
burn the midnight oil|work or study late into the night
back to the drawing board|start over after an earlier plan did not work
the ball is in your court|it is now your turn to decide or take action
cost an arm and a leg|be extremely expensive
let the cat out of the bag|accidentally reveal a secret
pull someone's leg|tease or joke with someone playfully
spill the beans|disclose secret or private information
on the same page|sharing the same understanding or plan
get cold feet|become nervous and hesitate right before doing something
in the same boat|facing the same difficult situation together
jump the gun|start too early before the right moment
miss the boat|be too slow and lose an opportunity
read between the lines|pick up an unstated meaning from context
see eye to eye|agree with someone on a point
take it with a grain of salt|treat a claim cautiously rather than as proven fact
throw in the towel|admit defeat and stop trying
up in the air|still undecided or uncertain
weather the storm|get through a difficult period safely
a blessing in disguise|something that looks bad at first but turns out helpful
add fuel to the fire|make an already tense situation worse
barking up the wrong tree|pursuing the wrong lead or blaming the wrong cause
beat around the bush|avoid getting straight to the main point
burn bridges|damage a relationship so badly you cannot go back
call it a day|stop working for the rest of the day
compare apples and oranges|compare two things that are too different to judge the same way
cry over spilled milk|waste energy regretting a mistake that cannot be undone
every cloud has a silver lining|even a difficult situation can hold a small upside
get out of hand|become too chaotic to control
give someone the benefit of the doubt|choose to trust someone's explanation without full proof
go the extra mile|put in more effort than expected
hang in there|stay patient and keep going through a tough stretch
keep your fingers crossed|hope that something turns out well
kill two birds with one stone|accomplish two goals with a single action
"""

_FOREIGN_PHRASES = """
Spanish|please|por favor
Spanish|excuse me|disculpa or perdon
Spanish|good morning|buenos dias
Spanish|good night|buenas noches
Spanish|see you later|hasta luego
French|thank you|merci
French|please|s'il vous plait
French|good evening|bonsoir
French|excuse me|excusez-moi
French|goodbye|au revoir
German|thank you|danke
German|please|bitte
German|good morning|guten Morgen
German|goodbye|auf Wiedersehen
German|excuse me|Entschuldigung
Italian|thank you|grazie
Italian|please|per favore
Italian|good morning|buongiorno
Italian|good evening|buonasera
Italian|excuse me|scusa or mi scusi
Japanese|thank you|arigatou gozaimasu
Japanese|excuse me|sumimasen
Japanese|good morning|ohayou gozaimasu
Japanese|good evening|konbanwa
Japanese|goodbye|sayounara
Korean|thank you|gamsahamnida
Korean|hello|annyeonghaseyo
Korean|excuse me|sillyehamnida
Portuguese|good morning|bom dia
Portuguese|please|por favor
Portuguese|goodbye|tchau or adeus
Dutch|thank you|dank je wel
Dutch|good morning|goedemorgen
Swedish|thank you|tack
Swedish|hello|hej
Polish|thank you|dziekuje
Polish|good morning|dzien dobry
Greek|thank you|efcharisto
Greek|good morning|kalimera
Turkish|thank you|tesekkur ederim
Turkish|good morning|gunaydin
Arabic|thank you|shukran
Arabic|hello|marhaba
Hindi|thank you|dhanyavaad
Hindi|hello|namaste
Armenian|thank you|shnorhakalutyun
Armenian|hello|barev
"""

# ---------------------------------------------------------------------------
# 5. Structured Domain Facts (Elements, Instruments, Planets, Units, etc.)
# ---------------------------------------------------------------------------
_EXTRA_FACTS = """
Mercury|the smallest planet in our solar system|It completes an orbit around the Sun in just eighty-eight Earth days.
Venus|the brightest natural object in Earth's night sky after the Moon|It rotates backward compared to most planets.
Mars|the Red Planet|Its reddish color comes from iron oxide dust covering much of its surface.
Jupiter|the largest planet in our solar system|Its Great Red Spot is a giant storm larger than Earth.
Saturn|the gas giant famous for its wide icy rings|It has a lower average density than liquid water.
Uranus|the ice giant that spins on its side|Its rotational axis is tilted nearly ninety-eight degrees.
Neptune|the farthest major planet from the Sun|It has some of the fastest sustained winds in the solar system.
Pluto|the best-known dwarf planet in the Kuiper Belt|It has a bright heart-shaped nitrogen ice plain called Tombaugh Regio.
Europa|an icy moon of Jupiter|Scientists think it hides a salty liquid ocean beneath its frozen crust.
Titan|Saturn's largest moon|It is the only moon known to have a thick atmosphere and liquid surface lakes of methane.
the Nile|one of the longest rivers in the world|It flows northward through northeastern Africa into the Mediterranean Sea.
the Amazon|the river with the largest water discharge on Earth|Its basin holds the world's largest tropical rainforest.
the Yangtze|the longest river in Asia|It flows from the Tibetan Plateau to the East China Sea near Shanghai.
the Mississippi|North America's second-longest river system|It drains much of the central United States into the Gulf of Mexico.
the Danube|Europe's second-longest river|It flows through or borders ten countries on its way to the Black Sea.
the Rhine|a major western European river|It runs from the Swiss Alps to the North Sea in the Netherlands.
the Mekong|a major river in Southeast Asia|It flows through six countries before emptying into the South China Sea.
the Ganges|a major river of northern India and Bangladesh|It rises in the Himalayas and empties into the Bay of Bengal.
Mount Everest|the highest mountain above sea level|Its summit sits on the border of Nepal and China at about eight thousand eight hundred forty-nine meters.
Kilimanjaro|the highest mountain in Africa|It is a dormant volcano rising freely above the Tanzanian plains.
Denali|the highest peak in North America|It is located in Alaska and rises over six thousand one hundred meters.
Mont Blanc|the highest peak in the Alps|It sits on the border between France and Italy.
Aconcagua|the highest peak in South America|It stands in the Andes of Argentina near the Chilean border.
Mount Fuji|Japan's tallest mountain|It is a nearly symmetrical volcanic cone southwest of Tokyo.
Lake Baikal|the deepest freshwater lake on Earth|Located in Siberia, it holds roughly a fifth of the world's unfrozen surface fresh water.
Lake Superior|the largest of North America's Great Lakes by area|It borders both the United States and Canada.
Lake Victoria|Africa's largest lake by area|It is bordered by Kenya, Tanzania, and Uganda.
the Dead Sea|one of the saltiest bodies of water on Earth|Its high salinity makes swimmers float effortlessly.
the Caspian Sea|the world's largest enclosed inland body of water|It sits between Europe and Asia and is bordered by five countries.
"""


# ---------------------------------------------------------------------------
# 8. Chemical Elements: Element | Symbol | Atomic Number | Category/Use
# ---------------------------------------------------------------------------
_ELEMENTS = """
Hydrogen|H|1|the lightest element and main fuel of stars
Helium|He|2|a light noble gas used to fill balloons and cool superconducting magnets
Lithium|Li|3|a soft alkali metal widely used in rechargeable batteries
Beryllium|Be|4|a lightweight metal used in aerospace parts and X-ray windows
Boron|B|5|a metalloid used in borosilicate glass and fiberglass
Carbon|C|6|the backbone element of organic life, forming both diamond and graphite
Nitrogen|N|7|a colorless gas that makes up about seventy-eight percent of Earth's air
Oxygen|O|8|the reactive gas essential for respiration and combustion
Fluorine|F|9|the most reactive halogen, used in toothpaste compounds and nonstick coatings
Neon|Ne|10|a noble gas famous for glowing bright red-orange in electric signs
Sodium|Na|11|a reactive alkali metal found in table salt and street lamps
Magnesium|Mg|12|a light metal found in chlorophyll and lightweight alloys
Aluminum|Al|13|a light, corrosion-resistant metal used in aircraft and beverage cans
Silicon|Si|14|a semiconductor metalloid used in computer chips and glass
Phosphorus|P|15|a nonmetal essential for DNA, bones, and matchboxes
Sulfur|S|16|a yellow nonmetal used in sulfuric acid and rubber vulcanization
Chlorine|Cl|17|a halogen used to disinfect drinking water and make PVC plastic
Argon|Ar|18|an inert noble gas that makes up nearly one percent of Earth's atmosphere
Potassium|K|19|an essential electrolyte metal found in bananas and fertilizers
Calcium|Ca|20|an alkaline earth metal vital for bones, teeth, and limestone
Titanium|Ti|22|a strong, lightweight, corrosion-resistant metal used in implants and jets
Chromium|Cr|24|a hard, shiny metal used in stainless steel and chrome plating
Manganese|Mn|25|a metal essential for steelmaking and dry-cell batteries
Iron|Fe|26|the main metal in steel and the oxygen carrier in hemoglobin
Cobalt|Co|27|a transition metal used in blue pigments, superalloys, and battery cathodes
Nickel|Ni|28|a silvery metal used in coins, stainless steel, and rechargeable batteries
Copper|Cu|29|a reddish metal prized for electrical wiring and plumbing
Zinc|Zn|30|a metal used to galvanize steel against rust and make brass
Gallium|Ga|31|a soft metal that melts just above room temperature and powers LEDs
Germanium|Ge|32|a semiconductor used in fiber optics and infrared lenses
Arsenic|As|33|a toxic metalloid used in specialized semiconductors and wood preservatives
Selenium|Se|34|a trace mineral used in glassmaking and solar cells
Bromine|Br|35|the only nonmetallic element that is liquid at room temperature
Krypton|Kr|36|a noble gas used in high-speed camera flashes and specialty bulbs
Rubidium|Rb|37|a soft alkali metal used in atomic clocks and vacuum tubes
Strontium|Sr|38|an alkaline earth metal that gives fireworks a bright crimson red color
Zirconium|Zr|40|a heat-resistant metal used in ceramics and nuclear reactor cladding
Molybdenum|Mo|42|a high-melting metal used to strengthen steel alloys
Palladium|Pd|46|a precious metal used in catalytic converters and electronics
Silver|Ag|47|the element with the highest electrical and thermal conductivity
Cadmium|Cd|48|a soft metal historically used in pigments and rechargeable batteries
Tin|Sn|50|a malleable metal used in solder, bronze, and food-can coatings
Antimony|Sb|51|a metalloid used in flame retardants and lead-acid battery alloys
Iodine|I|53|a halogen essential for thyroid hormones and medical antiseptics
Xenon|Xe|54|a heavy noble gas used in cinema projectors and spacecraft ion thrusters
Cesium|Cs|55|a reactive alkali metal used to define the second in atomic clocks
Barium|Ba|56|an alkaline earth metal used in medical X-ray imaging and green fireworks
Lanthanum|La|57|a rare earth metal used in camera lenses and hybrid car batteries
Neodymium|Nd|60|a rare earth metal used to make the strongest permanent magnets
Tungsten|W|74|the metal with the highest melting point, used in lamp filaments and drill bits
Osmium|Os|76|the densest naturally occurring element on Earth
Iridium|Ir|77|an extremely corrosion-resistant metal abundant in the asteroid layer from the dinosaur extinction
Platinum|Pt|78|a dense precious metal used in catalytic converters and fine jewelry
Gold|Au|79|a malleable, tarnish-free precious metal used in electronics and jewelry
Mercury|Hg|80|the only metal that is liquid at standard room temperature
Lead|Pb|82|a dense, soft metal used in radiation shielding and car batteries
Bismuth|Bi|83|a heavy metal famous for rainbow iridescent crystals and stomach medicine
Radium|Ra|88|a strongly radioactive alkaline earth metal discovered by Marie and Pierre Curie
Uranium|U|92|a heavy radioactive metal used as fuel in nuclear power reactors
Plutonium|Pu|94|a synthetic radioactive metal used in deep-space radioisotope generators
"""

# ---------------------------------------------------------------------------
# 9. US States: State | Capital | Region | Notable Feature
# ---------------------------------------------------------------------------
_US_STATES = """
Alabama|Montgomery|the Southeast|the U.S. Space and Rocket Center in Huntsville
Alaska|Juneau|the Pacific Northwest|Denali, the highest peak in North America
Arizona|Phoenix|the Southwest|the Grand Canyon
Arkansas|Little Rock|the South|Hot Springs National Park
California|Sacramento|the West Coast|Yosemite National Park and Silicon Valley
Colorado|Denver|the Mountain West|the Rocky Mountains and Mesa Verde
Connecticut|Hartford|New England|Yale University and historic maritime towns
Delaware|Dover|the Mid-Atlantic|being the first state to ratify the U.S. Constitution
Florida|Tallahassee|the Southeast|the Everglades and Kennedy Space Center
Georgia|Atlanta|the Southeast|Savannah's historic squares and the Okefenokee Swamp
Hawaii|Honolulu|the Pacific|active volcanoes like Kilauea and Waimea Canyon
Idaho|Boise|the Mountain West|Craters of the Moon and famous potato farms
Illinois|Springfield|the Midwest|Chicago's Lake Michigan skyline
Indiana|Indianapolis|the Midwest|the Indianapolis 500 motor race
Iowa|Des Moines|the Midwest|vast cornfields and the Iowa State Fair
Kansas|Topeka|the Great Plains|the Tallgrass Prairie National Preserve
Kentucky|Frankfort|the South|Mammoth Cave, the world's longest known cave system
Louisiana|Baton Rouge|the South|New Orleans jazz heritage and bayou wetlands
Maine|Augusta|New England|Acadia National Park and rugged rocky coastline
Maryland|Annapolis|the Mid-Atlantic|Chesapeake Bay and the U.S. Naval Academy
Massachusetts|Boston|New England|the Freedom Trail and Cape Cod
Michigan|Lansing|the Midwest|bordering four of the five Great Lakes
Minnesota|Saint Paul|the Midwest|having more than ten thousand lakes
Mississippi|Jackson|the South|the Mississippi Delta and blues music history
Missouri|Jefferson City|the Midwest|the Gateway Arch in St. Louis and the Ozarks
Montana|Helena|the Mountain West|Glacier National Park and Big Sky Country
Nebraska|Lincoln|the Great Plains|Chimney Rock and the Sandhills
Nevada|Carson City|the West|the Mojave Desert and Lake Tahoe's eastern shore
New Hampshire|Concord|New England|Mount Washington and the White Mountains
New Jersey|Trenton|the Mid-Atlantic|the Jersey Shore and the Pine Barrens
New Mexico|Santa Fe|the Southwest|Carlsbad Caverns and White Sands National Park
New York|Albany|the Northeast|Niagara Falls and the Adirondack Mountains
North Carolina|Raleigh|the Southeast|the Outer Banks and the Blue Ridge Mountains
North Dakota|Bismarck|the Great Plains|Theodore Roosevelt National Park
Ohio|Columbus|the Midwest|the Rock and Roll Hall of Fame in Cleveland
Oklahoma|Oklahoma City|the South Central region|the Wichita Mountains and Route 66 heritage
Oregon|Salem|the Pacific Northwest|Crater Lake, the deepest lake in the United States
Pennsylvania|Harrisburg|the Mid-Atlantic|Independence Hall in Philadelphia and the Pocono Mountains
Rhode Island|Providence|New England|being the smallest U.S. state by land area
South Carolina|Columbia|the Southeast|Charleston's historic district and Congaree National Park
South Dakota|Pierre|the Great Plains|Mount Rushmore and Badlands National Park
Tennessee|Nashville|the South|Great Smoky Mountains National Park and country music history
Texas|Austin|the South Central region|Big Bend National Park and Johnson Space Center
Utah|Salt Lake City|the Mountain West|Arches and Zion National Parks
Vermont|Montpelier|New England|the Green Mountains and maple syrup production
Virginia|Richmond|the Southeast|Shenandoah National Park and Jamestown
Washington|Olympia|the Pacific Northwest|Mount Rainier and Olympic National Park
West Virginia|Charleston|Appalachia|New River Gorge National Park
Wisconsin|Madison|the Midwest|Door County and dairy farming heritage
Wyoming|Cheyenne|the Mountain West|Yellowstone and Grand Teton National Parks
"""

# ---------------------------------------------------------------------------
# 10. World Cities: City | Country | Known For
# ---------------------------------------------------------------------------
_WORLD_CITIES = """
Kyoto|Japan|historic wooden temples, shrines, and traditional gardens
Barcelona|Spain|Antoni Gaudi's architecture including the Sagrada Familia
Florence|Italy|Renaissance art and Brunelleschi's cathedral dome
Venice|Italy|its network of canals, gondolas, and St. Mark's Square
Edinburgh|Scotland|its hilltop castle and annual arts festival
Zurich|Switzerland|banking, lakeside views, and easy rail access to the Alps
Geneva|Switzerland|international diplomacy and CERN nearby
Munich|Germany|Bavarian architecture, museums, and Oktoberfest
Hamburg|Germany|one of Europe's largest seaports and the Elbphilharmonie hall
Salzburg|Austria|Mozart's birthplace and Alpine baroque architecture
Krakow|Poland|its medieval market square and Wawel Castle
Bruges|Belgium|preserved medieval canals and cobbled lanes
Rotterdam|Netherlands|bold modern architecture and Europe's busiest port
Gothenburg|Sweden|maritime canals, seafood, and coastal archipelago islands
Bergen|Norway|colorful wooden Bryggen wharf and nearby western fjords
Porto|Portugal|riverfront terraced houses and port wine cellars
Seville|Spain|Andalusian plazas, flamenco, and the Alcazar palace
Dubrovnik|Croatia|walled stone ramparts overlooking the Adriatic Sea
Istanbul|Turkey|straddling Europe and Asia across the Bosphorus Strait
Marrakech|Morocco|vibrant souks, red sandstone walls, and Jemaa el-Fnaa square
Cape Town|South Africa|Table Mountain and the Cape Peninsula coastline
Alexandria|Egypt|its ancient lighthouse heritage and Mediterranean harbor
Nairobi|Kenya|having a wildlife national park right next to the city skyline
Mumbai|India|India's financial hub, Bollywood cinema, and Arabian Sea waterfront
Jaipur|India|pink-tinted historic palaces and hill forts in Rajasthan
Varanasi|India|ancient riverside ghats along the Ganges
Chiang Mai|Thailand|mountain temples and night markets in northern Thailand
Ho Chi Minh City|Vietnam|lively street markets, French-era buildings, and the Mekong region
Penang|Malaysia|George Town's street art and celebrated street food
Busan|South Korea|beaches, mountain temples, and South Korea's largest port
Osaka|Japan|street food culture, comedy, and Osaka Castle
Sapporo|Japan|winter snow festivals and northern Hokkaido cuisine
Shanghai|China|the Pudong skyline and historic Bund riverfront
Chengdu|China|giant panda reserves and spicy Sichuan cuisine
Xi'an|China|the Terracotta Army and ancient Silk Road starting point
Sydney|Australia|its sail-shaped Opera House and dramatic natural harbor
Melbourne|Australia|laneway coffee culture, arts, and tram network
Auckland|New Zealand|volcanic cones and two scenic harbors
Vancouver|Canada|coastal mountains meeting Pacific oceanfront parks
Montreal|Canada|French-speaking culture, jazz festivals, and Mount Royal
Toronto|Canada|the CN Tower and neighborhoods along Lake Ontario
Quebec City|Canada|walled Old Town overlooking the St. Lawrence River
Guadalajara|Mexico|mariachi music heritage and colonial plazas
Oaxaca|Mexico|indigenous crafts, mole cuisine, and Monte Alban ruins
Medellin|Colombia|year-round spring climate and hillside cable cars
Cusco|Peru|ancient Inca stonework and being the gateway to Machu Picchu
Valparaiso|Chile|steep colorful hillsides and historic funiculars
Rio de Janeiro|Brazil|Sugarloaf Mountain, Copacabana Beach, and Carnival
Salvador|Brazil|Afro-Brazilian music, dance, and Pelourinho's pastel streets
Mendoza|Argentina|Andean foothill vineyards and Malbec wine
San Francisco|the United States|the Golden Gate Bridge, cable cars, and steep hills
Seattle|the United States|the Space Needle, Puget Sound, and Pacific Northwest coffee culture
New Orleans|the United States|jazz music, Creole cuisine, and the French Quarter
Savannah|the United States|moss-draped oak squares and historic coastal districts
Santa Fe|the United States|adobe architecture and Southwestern art galleries
"""

# ---------------------------------------------------------------------------
# 11. Notable Figures: Name | Field | Achievement
# ---------------------------------------------------------------------------
_NOTABLE_FIGURES = """
Marie Curie|physics and chemistry|pioneering research on radioactivity and winning Nobel Prizes in two sciences
Albert Einstein|theoretical physics|developing the theories of special and general relativity
Isaac Newton|physics and mathematics|formulating the laws of motion, universal gravitation, and calculus
Galileo Galilei|astronomy and physics|improving the telescope and observing Jupiter's four largest moons
Ada Lovelace|computing|writing the first published algorithm intended for a computing machine
Alan Turing|computer science|formalizing computation and helping break Enigma ciphers during World War II
Grace Hopper|computer science|building early compilers and helping design the COBOL language
Claude Shannon|information theory|founding modern information theory and digital circuit design
Katherine Johnson|orbital mechanics|calculating critical flight trajectories for early NASA space missions
Rosalind Franklin|biophysics|capturing X-ray diffraction images crucial to revealing DNA's double helix
Charles Darwin|natural history|proposing evolution by natural selection in On the Origin of Species
Gregor Mendel|genetics|discovering the basic laws of biological inheritance through pea plant experiments
Louis Pasteur|microbiology|establishing germ theory, pasteurization, and early vaccines
Alexander Fleming|medicine|discovering penicillin, the first widely effective antibiotic
Nikola Tesla|electrical engineering|pioneering alternating-current induction motors and polyphase power
Michael Faraday|electromagnetism|discovering electromagnetic induction, the basis of electric generators
James Clerk Maxwell|physics|unifying electricity, magnetism, and light into four fundamental equations
Richard Feynman|quantum physics|advancing quantum electrodynamics and famous diagrams of particle interactions
Emmy Noether|mathematics|proving the theorem linking physical symmetries to conservation laws
Carl Friedrich Gauss|mathematics|major breakthroughs across number theory, statistics, and electromagnetism
Leonhard Euler|mathematics|foundational work in graph theory, calculus, and modern math notation
Archimedes|ancient mathematics and engineering|discovering principles of buoyancy, levers, and early calculus methods
Johannes Kepler|astronomy|discovering that planets move in elliptical orbits around the Sun
Nicolaus Copernicus|astronomy|proposing a Sun-centered model of the solar system
Edwin Hubble|astronomy|showing that galaxies exist beyond the Milky Way and that the universe is expanding
Carl Sagan|astronomy and science communication|co-creating Cosmos and popularizing planetary science
Rachel Carson|marine biology and conservation|writing Silent Spring, which launched modern environmental awareness
Jane Goodall|primatology|transforming our understanding of wild chimpanzees through decades of field study
Leonardo da Vinci|Renaissance art and engineering|painting the Mona Lisa and filling notebooks with scientific designs
Michelangelo|Renaissance sculpture and painting|sculpting David and painting the Sistine Chapel ceiling
Vincent van Gogh|Post-Impressionist painting|creating expressive works like The Starry Night and Sunflowers
Claude Monet|Impressionist painting|capturing changing light in series like Water Lilies and Haystacks
Pablo Picasso|modern art|co-founding Cubism and painting Guernica
Frida Kahlo|painting|unflinching self-portraits rooted in Mexican folk culture
Hokusai|Japanese woodblock art|creating The Great Wave off Kanagawa and Thirty-Six Views of Mount Fuji
Rembrandt|Dutch Golden Age painting|mastering light and shadow in portraits like The Night Watch
Johannes Vermeer|Dutch Golden Age painting|intimate sunlit domestic scenes such as Girl with a Pearl Earring
Wolfgang Amadeus Mozart|Classical music|composing over six hundred works including operas, symphonies, and concertos
Ludwig van Beethoven|Classical and Romantic music|bridging eras with nine symphonies including his Ninth composed while deaf
Johann Sebastian Bach|Baroque music|mastering counterpoint in the Brandenburg Concertos and Well-Tempered Clavier
Frederic Chopin|Romantic music|composing poetic piano nocturnes, preludes, and ballades
Pyotr Ilyich Tchaikovsky|Romantic music|writing ballets like Swan Lake and The Nutcracker
Miles Davis|jazz|reshaping modern jazz across cool jazz, modal jazz, and fusion
Nina Simone|music|blending jazz, blues, classical piano, and civil rights protest songs
William Shakespeare|literature|writing thirty-nine plays including Hamlet, Macbeth, and The Tempest
Jane Austen|literature|sharp social comedies of manners such as Pride and Prejudice and Emma
Mary Shelley|literature|writing Frankenstein, widely viewed as an early cornerstone of science fiction
Charles Dickens|literature|vivid Victorian novels like Great Expectations and A Tale of Two Cities
Leo Tolstoy|literature|writing sweeping Russian epics including War and Peace and Anna Karenina
Fyodor Dostoevsky|literature|psychological novels such as Crime and Punishment and The Brothers Karamazov
Gabriel Garcia Marquez|literature|popularizing magical realism in One Hundred Years of Solitude
Jorge Luis Borges|literature|inventive short stories exploring labyrinths, mirrors, and infinity
Toni Morrison|literature|Nobel-winning novels exploring African American history such as Beloved
Virginia Woolf|literature|pioneering modernist stream-of-consciousness fiction like Mrs Dalloway
Homer|ancient Greek poetry|the epic poems the Iliad and the Odyssey
Dante Alighieri|Italian literature|writing the Divine Comedy, shaping the modern Italian language
Miguel de Cervantes|Spanish literature|writing Don Quixote, often called the first modern European novel
Ibn Battuta|medieval travel|journeying over seventy thousand miles across Africa, Asia, and Europe
Zheng He|maritime exploration|commanding massive fifteenth-century Ming Dynasty treasure fleets
Tim Berners-Lee|computer science|inventing the World Wide Web, HTTP, and HTML
"""

# ---------------------------------------------------------------------------
# 12. Animals & Nature: Animal | Group/Habitat | Key Trait
# ---------------------------------------------------------------------------
_ANIMALS = """
the blue whale|the open ocean|it is the largest animal ever known to have lived on Earth
the cheetah|African savannas|it is the fastest land animal, reaching bursts around seventy miles per hour
the peregrine falcon|cliffs and cities worldwide|it reaches over two hundred miles per hour in a hunting dive
the octopus|marine reefs and sea floors|it has three hearts, blue copper-based blood, and remarkable camouflage
the sea otter|North Pacific kelp forests|it floats on its back and uses rocks as tools to crack shellfish
the emperor penguin|Antarctic sea ice|males incubate a single egg on their feet through the polar winter
the arctic tern|polar to polar coastlines|it completes the longest annual migration of any bird, pole to pole
the monarch butterfly|North American meadows and Mexican forests|multi-generational migrations carry it thousands of miles south each autumn
the hummingbird|the Americas|it can hover in place and fly backward by beating its wings dozens of times a second
the chameleon|warm forests and scrublands|it shifts skin color for communication and moves each eye independently
the platypus|eastern Australian rivers|it is a rare egg-laying mammal with a duck-like bill that senses electric fields
the axolotl|Mexican freshwater lakes|it stays aquatic into adulthood and can regrow entire limbs and organs
the tardigrade|mosses, oceans, and soil worldwide|this microscopic creature survives extreme freezing, radiation, and vacuum
the honeybee|meadows and hives worldwide|it communicates food directions using a figure-eight waggle dance
the African elephant|sub-Saharan savannas and forests|it is the largest land mammal and communicates with low infrasound rumbles
the giraffe|African savannas|it is the tallest land animal, with the same seven neck vertebrae as humans
the snow leopard|Central Asian high mountains|its thick spotted coat and long tail help it balance on steep rocky cliffs
the pangolin|African and Asian forests|it is the only mammal covered in protective keratin scales
the red kangaroo|Australian outback plains|it uses elastic tendons in its hind legs to bound efficiently across vast distances
the koala|eastern Australian eucalyptus forests|it sleeps up to twenty hours a day while digesting tough eucalyptus leaves
the giant panda|bamboo forests of central China|it spends most of its waking hours eating bamboo despite belonging to the bear family
the sloth|Central and South American rainforests|it hangs upside down with a super-slow metabolism and algae growing in its fur
the beaver|North American and Eurasian streams|it builds dams and lodges that reshape wetlands for whole ecosystems
the dolphin|coastal and open oceans|it navigates and hunts using high-frequency biological echolocation
the bat|caves, forests, and cities worldwide|it is the only mammal capable of true sustained flight
the owl|forests, grasslands, and tundra|fringed wing feathers let it fly almost silently at night
the flamingo|alkaline lagoons and wetlands|its pink color comes from carotenoid pigments in the algae and shrimp it eats
the komodo dragon|Indonesian islands|it is the largest living lizard and relies on a keen forked tongue to track scent
the green sea turtle|tropical and subtropical oceans|females return to the very beaches where they hatched to lay eggs
the salmon|North Atlantic and Pacific rivers and seas|it swims upstream against rapids to spawn in the freshwater stream where it was born
the clownfish|Indo-Pacific coral reefs|it lives safely inside stinging sea anemones thanks to a protective mucus layer
the electric eel|South American freshwater rivers|it generates strong electric shocks using specialized muscle-like organs
the meerkat|southern African deserts|groups post upright sentries to scan for hawks while others forage
the wolf|northern forests, tundra, and plains|packs coordinate hunts and communicate across miles by howling
the polar bear|Arctic sea ice|its fur is actually translucent over black skin that absorbs heat
the camel|arid deserts of Africa and Asia|its hump stores fat for energy rather than liquid water
the narwhal|Arctic waters|its long spiral tusk is actually an elongated sensory tooth
the puffin|North Atlantic sea cliffs|it dives underwater using its wings like flippers to catch small fish
the albatross|the Southern Ocean|its massive wingspan lets it glide for hours without flapping
the dragonfly|freshwater ponds and marshes|it hunts mid-air with near-360-degree vision and four independently controlled wings
the firefly|warm summer meadows and woods|it produces cold bioluminescent light to attract mates at dusk
the coral polyp|warm shallow tropical seas|tiny colonies secrete calcium carbonate skeletons that build vast reefs
the mangrove tree|tropical coastal estuaries|its stilt roots filter salt water and shelter juvenile fish from storms
the giant sequoia|California's Sierra Nevada|it is among the largest and longest-lived trees on Earth
the Venus flytrap|coastal bogs of the Carolinas|sensitive trigger hairs snap its leaf trap shut on insects for nitrogen
"""

# ---------------------------------------------------------------------------
# 13. Food & Cooking: Item | Origin or Category | Description/Tip
# ---------------------------------------------------------------------------
_FOOD_AND_COOKING = """
risotto|northern Italian cooking|arborio or carnaroli rice stirred gradually with warm broth until creamy
miso|Japanese cuisine|a savory paste made by fermenting soybeans with salt and koji mold
kimchi|Korean cuisine|salted and fermented vegetables, most commonly napa cabbage and radish, seasoned with chili and garlic
tahini|Middle Eastern cuisine|a rich paste ground from toasted or hulled sesame seeds
harissa|North African cuisine|a smoky, spicy chili paste blended with garlic, caraway, coriander, and olive oil
garam masala|South Asian cooking|a warm aromatic blend of toasted ground spices such as cardamom, cinnamon, cloves, and cumin
saffron|the crocus flower|dried crimson stigmas prized as the world's most expensive spice by weight
tempeh|Indonesian cuisine|whole soybeans bound into a firm cake by natural fermentation
ghee|South Asian cooking|clarified butter simmered until milk solids brown slightly and are strained away, raising the smoke point
chimichurri|Argentinian cuisine|a bright uncooked sauce of chopped parsley, garlic, oregano, vinegar, and olive oil
pesto|Genoa in northern Italy|a fresh sauce of crushed basil, pine nuts, garlic, olive oil, and aged hard cheese
bechamel|classic French cuisine|a smooth white mother sauce made by whisking milk into a butter-and-flour roux
hollandaise|classic French cuisine|a warm emulsion of egg yolks, melted butter, and lemon juice
roux|French cooking|equal parts fat and flour cooked together to thicken soups, stews, and sauces
mirepoix|French cooking|an aromatic base of diced onions, carrots, and celery sauteed gently in fat
sofrito|Spanish and Latin American cooking|a slow-cooked aromatic base of onions, garlic, peppers, and often tomatoes
dashi|Japanese cooking|a clear savory stock steeped from kelp and dried bonito flakes or shiitake mushrooms
pho|Vietnamese cuisine|an aromatic noodle soup built on slow-simmered spiced broth, rice noodles, and fresh herbs
ramen|Japanese cuisine|wheat noodles served in savory broth topped with items like soft-boiled egg, scallions, and nori
bibimbap|Korean cuisine|a warm rice bowl topped with seasoned vegetables, chili paste, and often a fried egg
shakshuka|North African and Middle Eastern cuisine|eggs gently poached in a spiced tomato and red pepper sauce
falafel|Middle Eastern cuisine|crisp fried patties made from soaked ground chickpeas or fava beans with herbs and spices
hummus|Middle Eastern cuisine|a smooth dip blended from cooked chickpeas, tahini, lemon juice, and garlic
paella|Valencia in Spain|a wide-pan saffron rice dish prized for the crispy toasted rice layer at the bottom
ceviche|Peruvian and coastal Latin American cuisine|fresh raw fish cured in bright citrus juice with onion, chili, and herbs
guacamole|Mexican cuisine|mashed ripe avocado seasoned with lime juice, salt, onion, cilantro, and chili
mole|Mexican cuisine|a complex slow-simmered sauce combining dried chilies, spices, nuts, and sometimes dark chocolate
sourdough|traditional baking|bread leavened by a wild starter of naturally occurring yeast and lactic acid bacteria
brioche|French baking|an enriched, tender bread made with generous amounts of butter and eggs
focaccia|Italian baking|a dimpled oven-baked flatbread drizzled richly with olive oil and flaky salt
blanching|a kitchen technique|briefly boiling vegetables and then plunging them into ice water to lock in bright color and crispness
deglazing|a kitchen technique|pouring wine, broth, or water into a hot pan to dissolve browned flavor bits from the bottom
braising|a kitchen technique|browning food first and then cooking it slowly in a covered pot with a small amount of liquid
caramelization|food chemistry|heating sugars until they break down into deep amber colors and rich nutty flavors
the Maillard reaction|food chemistry|a chemical reaction between amino acids and sugars at high heat that browns seared food and builds savory flavor
tempering chocolate|pastry work|carefully melting and cooling chocolate so cocoa butter crystals align for a glossy snap
proofing dough|bread baking|letting shaped yeast dough rest and rise before it goes into the oven
scoring bread|bread baking|slashing the top of a loaf before baking so steam escapes cleanly and the crust expands evenly
emulsifying|a kitchen technique|dispersing tiny droplets of oil evenly into a water-based liquid like vinegar, often with mustard or egg yolk
resting steak|cooking practice|letting cooked meat sit for several minutes so internal juices redistribute instead of spilling onto the board
"""

# ---------------------------------------------------------------------------
# 14. Tech, Computing & Networking: Term | Meaning | Practical Role
# ---------------------------------------------------------------------------
_TECH_CONCEPTS = """
DNS|the Domain Name System|translating human-readable domain names like example.com into numeric IP addresses
SSH|Secure Shell|opening an encrypted remote terminal session or copying files safely across a network
TLS|Transport Layer Security|encrypting internet connections so browsers and servers can communicate privately
API|Application Programming Interface|defining a structured contract so one software system can request data or actions from another
REST|Representational State Transfer|an architectural style for web APIs using standard HTTP verbs like GET, POST, PUT, and DELETE
JSON|JavaScript Object Notation|a lightweight human-readable text format for exchanging structured data
YAML|a human-friendly data serialization format|writing readable configuration files using indentation instead of braces
SQL|Structured Query Language|querying, filtering, joining, and updating tables in relational databases
ORM|Object-Relational Mapping|letting application code interact with database rows as native language objects
CRUD|Create, Read, Update, and Delete|the four fundamental operations for managing persistent records
ACID|Atomicity, Consistency, Isolation, and Durability|database transaction guarantees that prevent partial or corrupted writes
CDN|Content Delivery Network|caching web assets on edge servers closer to users to cut latency
VPN|Virtual Private Network|routing network traffic through an encrypted tunnel to another server
NAT|Network Address Translation|allowing many private home or office devices to share one public IP address
DHCP|Dynamic Host Configuration Protocol|automatically assigning IP addresses and network settings to devices when they join a network
CORS|Cross-Origin Resource Sharing|a browser security rule controlling whether one website can fetch resources from a different domain
OAuth|an open authorization standard|letting an app access limited account data using tokens without ever seeing your password
JWT|JSON Web Token|a compact signed token carrying claims about an authenticated user or session
CI/CD|Continuous Integration and Continuous Deployment|automatically testing code changes and shipping verified builds
Docker|a container platform|packaging an app with its exact dependencies so it runs consistently across machines
Kubernetes|a container orchestrator|scheduling, scaling, and healing clusters of containerized services automatically
Git|a distributed version control system|tracking source code history, branches, and collaborative merges
a git rebase|replaying commits onto a new base|creating a linear commit history instead of a merge commit
idempotency|repeating an operation safely|guaranteeing that running the same request once or multiple times produces the same final state
memoization|caching function results|storing computed outputs by their inputs so expensive repeated calls return instantly
pagination|splitting large results into pages|returning manageable chunks of records instead of overwhelming memory or bandwidth
rate limiting|capping request frequency|protecting servers from abuse, spikes, or runaway client loops
load balancing|distributing incoming traffic|spreading requests across multiple backend servers for speed and reliability
sharding|horizontal database partitioning|splitting a very large table across multiple database nodes by key
a reverse proxy|a server sitting in front of backends|handling TLS termination, routing, caching, and load balancing before traffic hits app servers
a webhook|an event-driven HTTP callback|pushing real-time notifications from one service to another instead of polling
WebSockets|a persistent full-duplex web protocol|letting a browser and server push messages back and forth over one open connection
garbage collection|automatic memory management|reclaiming heap memory that a running program can no longer reach
a race condition|a concurrency bug|happening when a program's outcome depends unpredictably on the timing of parallel threads or processes
a mutex|a mutual exclusion lock|ensuring only one thread accesses a shared resource at a time
an index in a database|a lookup data structure like a B-tree|speeding up table searches at the cost of extra storage and slightly slower writes
Big O notation|asymptotic complexity notation|describing how an algorithm's runtime or memory grows as input size scales up
a binary search|a divide-and-conquer search algorithm|finding a target in a sorted list in logarithmic time by halving the range each step
a bloom filter|a compact probabilistic set|testing quickly if an item is definitely absent or possibly present using very little memory
a checksum|a short integrity digest|detecting accidental corruption or tampering in downloaded files or packets
UTF-8|a variable-width Unicode encoding|representing every Unicode character while staying backward-compatible with ASCII
regex|regular expressions|matching and extracting structured patterns from text strings
backpressure|flow control in streaming pipelines|slowing down a fast producer when a downstream consumer cannot keep up
observability|logs, metrics, and distributed traces|understanding why a production system is slow or failing from its runtime outputs
a canary release|gradual deployment|rolling a new software version out to a small slice of traffic first to catch regressions early
"""

# ---------------------------------------------------------------------------
# 15. Space, Earth & Weather: Topic | Fact | Extra Detail
# ---------------------------------------------------------------------------
_SPACE_AND_EARTH = """
Mercury|the closest planet to the Sun|a year on Mercury lasts only eighty-eight Earth days
Venus|the hottest planet in our solar system|its thick carbon dioxide atmosphere traps heat in a runaway greenhouse effect
Mars|the Red Planet|iron oxide dust on its surface gives it its rusty color, and it hosts Olympus Mons
Jupiter|the largest planet in our solar system|its Great Red Spot is a giant storm larger than Earth that has raged for centuries
Saturn|the gas giant famous for its bright icy rings|its average density is lower than liquid water
Uranus|an ice giant that rotates nearly on its side|its extreme axial tilt creates decades-long polar seasons
Neptune|the farthest major planet from the Sun|supersonic methane winds sweep across its deep blue atmosphere
Europa|an icy moon of Jupiter|scientists believe a vast liquid saltwater ocean lies beneath its frozen crust
Titan|Saturn's largest moon|it has a thick hazy atmosphere and surface lakes of liquid methane and ethane
the Kuiper Belt|an icy ring beyond Neptune's orbit|it is home to Pluto and many other dwarf planets and comet bodies
the Oort Cloud|a distant spherical shell of icy objects|it is thought to be the source of long-period comets visiting the inner solar system
a light-year|a unit of astronomical distance, not time|it measures how far light travels in one year, roughly nine point five trillion kilometers
a neutron star|the ultra-dense collapsed core of a massive star|a single teaspoon of neutron star matter would weigh billions of tons on Earth
a supernova|the explosive death of a massive star|it forges heavy elements like gold and iron and scatters them into space
the Milky Way|our home barred spiral galaxy|it contains hundreds of billions of stars spanning roughly one hundred thousand light-years
the Andromeda Galaxy|the nearest large spiral galaxy to ours|it lies about two and a half million light-years away
tectonic plates|huge rigid slabs of Earth's outer shell|their slow motion drives earthquakes, volcanoes, and mountain building
the Ring of Fire|a horseshoe-shaped belt around the Pacific Ocean|it accounts for most of the world's active volcanoes and major earthquakes
the Mariana Trench|the deepest known part of Earth's oceans|its Challenger Deep drops nearly eleven kilometers below sea level
the jet stream|fast narrow ribbons of high-altitude wind|they steer storm systems and affect flight times across continents
El Nino|a periodic warming of central and eastern Pacific waters|it shifts rainfall and temperature patterns across the globe
the ozone layer|a region of the stratosphere rich in ozone gas|it absorbs most of the Sun's harmful ultraviolet radiation
the Coriolis effect|the apparent deflection of moving air and water due to Earth's rotation|it makes cyclones spin counterclockwise in the northern hemisphere and clockwise in the southern
aquifers|underground layers of water-bearing rock or sediment|they supply freshwater to wells and springs around the world
permafrost|ground that stays frozen for at least two consecutive years|thawing permafrost releases trapped carbon and methane into the atmosphere
"""

# ---------------------------------------------------------------------------
# 16. Sports, Music & Games: Subject | Category | Rule or Fact
# ---------------------------------------------------------------------------
_SPORTS_AND_MUSIC = """
a hat trick|sports|scoring three goals or three major successes by one player in a single game
offside in soccer|sports rules|being closer to the opponent's goal line than the ball and second-last defender when the ball is played forward
a triple-double in basketball|sports stats|reaching double digits in three statistical categories such as points, rebounds, and assists in one game
a grand slam in tennis|sports|winning all four major championships—Australian Open, French Open, Wimbledon, and US Open—in the same calendar year
a birdie in golf|sports scoring|completing a hole in one stroke under par
an eagle in golf|sports scoring|completing a hole in two strokes under par
a strike in bowling|sports scoring|knocking down all ten pins on the first roll of a frame
a spare in bowling|sports scoring|knocking down all ten pins using both rolls of a frame
castling in chess|board games|a special move where the king shifts two squares toward a rook and the rook jumps to the other side of the king
en passant in chess|board games|a special pawn capture allowed immediately after an opposing pawn advances two squares beside yours
stalemate in chess|board games|a draw that occurs when the player to move has no legal moves and their king is not in check
a cello|string instruments|a deep-voiced bowed string instrument played upright between the knees
a bassoon|woodwind instruments|a large double-reed woodwind known for its warm, reedy bass register
a french horn|brass instruments|a coiled brass instrument with a mellow resonant tone shaped partly by the player's hand inside the bell
a harpsichord|keyboard instruments|a Baroque keyboard that plucks strings with quills instead of striking them with hammers like a piano
a timpani|percussion instruments|large copper kettledrums that can be tuned to specific musical pitches with pedals
staccato|musical notation|playing each note short and crisp, separated from the next
legato|musical notation|playing notes smoothly and connected with no noticeable break between them
crescendo|musical notation|gradually growing louder over a musical passage
diminuendo|musical notation|gradually growing softer over a musical passage
an octave|music theory|the interval between one musical pitch and another with double its frequency
a chord progression|music theory|a sequence of chords played in order to establish harmony and motion in a piece
syncopation|music theory|accenting weak or off-beat rhythms to give music groove and surprise
improvisation|music performance|creating melodies or harmonies spontaneously in the moment, central to jazz and many folk traditions
a sonnet|poetry|a fourteen-line poem with a structured rhyme scheme, often written in iambic pentameter
a haiku|poetry|a traditional Japanese three-line poem typically following a five-seven-five syllable pattern
"""

# ---------------------------------------------------------------------------
# 17. Everyday Practical, Health, Finance & Science Q&A
# ---------------------------------------------------------------------------
_EXTRA_PRACTICAL_QA = """
Why does rubbing alcohol feel colder on skin than water?|Alcohol evaporates much faster than water, pulling heat away from your skin rapidly.
Why should you preheat an oven before baking?|Most baked goods rely on immediate steady heat so leaveners expand properly and crusts set evenly.
How do I tell if an egg is still fresh using water?|Place it in a bowl of water: a fresh egg sinks flat, while an older egg tilts or floats because its air pocket grew.
Why do onions make your eyes water when cut?|Cutting onion cells releases a sulfur gas that reacts with tears to form a mild irritant.
How can I reduce eye irritation when chopping onions?|Use a sharp knife, chill the onion first, or chop near good ventilation so less gas reaches your eyes.
Why does honey almost never spoil?|Honey has very low moisture and high acidity, making it hard for bacteria or mold to grow.
How do you fix crystallized honey?|Set the jar in warm water and stir gently until the sugar crystals dissolve again.
Why should cast-iron skillets be dried right after washing?|Standing water can oxidize iron quickly and cause surface rust.
What does seasoning a cast-iron pan actually do?|Baking thin layers of oil onto hot iron polymerizes them into a hard, protective, low-stick coating.
Why does bread go stale faster in the refrigerator than at room temperature?|Cold refrigerator temperatures speed up starch recrystallization, turning the crumb firm and dry.
How should you store ripe avocados if you aren't eating them right away?|Move ripe avocados into the refrigerator, which slows further ripening for several days.
Why do bananas turn brown faster in the fridge?|Cold air damages tropical banana peel cells, though the fruit inside stays sweet for a few days.
What is the purpose of a bay leaf in soup?|It adds subtle herbal, slightly eucalyptus-like background aroma that balances rich broths and stews.
Why do recipes ask for room-temperature butter when creaming with sugar?|Soft butter traps tiny air pockets when beaten with sugar, helping cakes bake up light and fluffy.
How do I keep brown sugar from turning rock hard?|Store it airtight, and add a terra-cotta saver or a small piece of bread if it starts drying out.
Why does shaking a soda bottle make it foam over?|Shaking creates countless tiny gas bubbles that give dissolved carbon dioxide sites to expand rapidly when pressure drops.
Why do ears pop on an airplane?|Cabin air pressure changes faster than the air trapped behind your eardrum, until swallowing opens the Eustachian tube to equalize it.
Why do fingers wrinkle after a long bath?|Blood vessels beneath the skin constrict slightly via a nervous-system reflex, creating grip-enhancing ridges.
Why do we yawn when tired or bored?|Yawning stretches jaw muscles, increases alertness slightly, and may help regulate brain temperature, though its exact purpose is still studied.
Why does spicy food feel hot even though its temperature isn't high?|Capsaicin activates the same nerve receptors on your tongue that normally detect physical heat.
Why does milk calm chili heat better than water?|Capsaicin is fat-soluble, and dairy proteins like casein bind to it and wash it away, while water just spreads it around.
Why does coffee wake you up?|Caffeine blocks adenosine receptors in the brain, temporarily preventing the chemical signal that makes you feel sleepy.
What is circadian rhythm?|It is your body's roughly twenty-four-hour internal clock that regulates sleep, hormones, and alertness using light cues.
Why does bright screen light at night make sleep harder?|Short-wavelength blue light signals daytime to your brain and suppresses melatonin release.
What is REM sleep?|Rapid Eye Movement sleep is the stage linked most closely with vivid dreaming and memory consolidation.
Why is stretching after a workout helpful?|Warm muscles lengthen more comfortably after exercise, helping maintain range of motion and ease tightness.
Why does sore muscle pain often peak a day or two after new exercise?|Delayed onset muscle soreness comes from microscopic repair and inflammation after unfamiliar physical load.
What is compound interest?|It is earning interest not only on your original money, but also on the interest that has already accumulated.
What is an index fund?|It is a low-cost investment fund that automatically tracks a broad market benchmark instead of trying to pick individual winners.
What is dollar-cost averaging?|It means investing a fixed amount on a regular schedule regardless of market swings to smooth out your purchase price.
What is an emergency fund for?|It is cash kept easily accessible to cover unexpected bills or income gaps without going into high-interest debt.
What does APR stand for on a loan or credit card?|Annual Percentage Rate, which expresses the yearly cost of borrowing including interest and certain fees.
What is diversification in investing?|Spreading investments across different assets or sectors so a drop in one area does not sink your whole portfolio.
What is a deductible on an insurance policy?|It is the amount you pay out of pocket before your insurance starts sharing the cost of a covered claim.
What is liquidity in finance?|How quickly and easily an asset can be converted into cash without losing much value.
Why do tires lose air pressure in cold weather?|Cooler air contracts inside the tire, dropping pressure by roughly one psi for every ten degrees Fahrenheit it cools.
What does checking engine oil on a dipstick tell you?|It shows both whether the oil level is safe and whether the oil looks dark or gritty enough to need changing.
Why shouldn't you use hot water on a frozen car windshield?|Sudden thermal expansion can crack cold glass; use a scraper and the car's defroster instead.
How do noise-canceling headphones reduce steady engine hum?|Microphones sample the outside sound and play an inverted sound wave that cancels out much of the low-frequency noise.
Why does Wi-Fi slow down through thick concrete walls?|High-frequency radio signals lose strength as dense materials absorb and reflect them.
What is the difference between 2.4 gigahertz and 5 gigahertz Wi-Fi?|Two-point-four gigahertz reaches farther through walls, while five gigahertz carries faster speeds over shorter distances.
Why does restarting a frozen computer often fix the problem?|Rebooting clears leaked memory, resets stuck background processes, and restores clean hardware state.
What is two-factor authentication?|It requires a second proof of identity—like an authenticator code or security key—in addition to your password.
Why is a password manager safer than reusing one strong password?|If one website gets breached, unique random passwords keep attackers from logging into your other accounts.
What is phishing?|A social-engineering scam where someone impersonates a trusted service to trick you into handing over credentials or money.
Why do solid-state drives load faster than spinning hard drives?|SSDs store data in flash memory with no moving mechanical read heads, cutting seek latency dramatically.
What is the difference between lossless and lossy audio compression?|Lossless formats like FLAC preserve every original audio sample; lossy formats like MP3 discard subtle details to shrink file size.
What does frame rate measure in video?|How many still images are displayed each second, such as twenty-four for film or sixty for smooth motion.
What does aperture control on a camera lens?|It adjusts the size of the lens opening, controlling both incoming light and how shallow the background blur looks.
What does ISO control in photography?|It changes the camera sensor's signal amplification, brightening dark shots at the cost of extra grain or noise.
What is the rule of thirds in photography?|Composing key subjects along imaginary lines dividing the frame into three equal rows and columns for balanced framing.
Why does the sky look blue on a clear day?|Air molecules scatter shorter blue wavelengths of sunlight in all directions much more strongly than red light.
Why are sunsets often orange and red?|When the Sun sits low, sunlight travels through more atmosphere, scattering away blue light and leaving warmer red and orange hues.
Why do clouds appear white most of the time?|Cloud droplets are much larger than air molecules, so they scatter all visible wavelengths of sunlight roughly equally.
Why do soap bubbles show swirling rainbow colors?|Light waves reflecting off the front and back surfaces of the thin soap film interfere constructively at different colors.
Why does ice float on liquid water?|Water expands into an open hexagonal crystal lattice when it freezes, making ice less dense than liquid water.
Why does metal feel colder than wood at the exact same room temperature?|Metal conducts heat away from your fingers much faster than wood does.
Why do double-pane windows insulate a room better?|The sealed pocket of air or inert gas trapped between the two glass panes slows heat transfer.
How does a thermos keep hot drinks hot and cold drinks cold?|A vacuum layer between its inner and outer walls blocks conduction and convection of heat.
Why does sound travel faster in water than in air?|Water molecules are packed much closer together, letting pressure vibrations pass from one to the next more quickly.
Why can't sound travel through outer space?|Sound requires a physical medium like air, water, or solid matter to carry vibrations, and space is nearly a vacuum.
What causes a sonic boom?|When an aircraft flies faster than the speed of sound, compressed pressure waves pile up into a shock wave heard on the ground.
Why does a spinning bicycle stay upright more easily when moving?|Steering geometry and forward momentum automatically steer the front wheel back underneath a lean.
Why do astronauts float on the International Space Station?|They are in continuous free fall around Earth together with the station, creating weightlessness even though gravity is still strong there.
Why do we always see the same side of the Moon from Earth?|The Moon is tidally locked, meaning it rotates once on its axis in the exact same time it takes to orbit Earth.
What causes ocean tides?|Mainly the gravitational pull of the Moon—and to a smaller degree the Sun—stretching Earth's oceans as the planet rotates.
Why do leap years add February twenty-ninth every four years?|Earth takes roughly three hundred sixty-five and a quarter days to orbit the Sun, so an extra day keeps calendars aligned with the seasons.
What is the difference between a solstice and an equinox?|Solstices mark the longest and shortest days of the year; equinoxes occur when day and night are nearly equal worldwide.
Why is it summer in Australia when it is winter in Europe?|Earth's tilted axis leans the southern hemisphere toward the Sun during December while tilting the northern hemisphere away.
What is photosynthesis?|The process plants use to turn sunlight, water, and carbon dioxide into sugars and oxygen.
Why do evergreens keep their needles in winter?|Waxy, narrow needles lose very little water and resist freezing damage better than wide flat leaves.
What is pollination?|Transferring pollen between flowers so plants can fertilize seeds and produce fruit.
What is a keystone species?|An organism whose presence shapes an entire ecosystem disproportionately to its numbers, such as wolves or sea otters.
What is herd immunity?|When enough people in a population are immune to an infection that it struggles to spread even to those who aren't vaccinated.
What is an antibody?|A specialized protein made by the immune system that recognizes and helps neutralize a specific invader like a virus or bacterium.
What is placebo effect?|Measurable symptom relief driven by a person's expectation and the clinical context rather than an active pharmaceutical ingredient.
What is cognitive dissonance?|The mental discomfort felt when holding two conflicting beliefs or acting against your own values.
What is confirmation bias?|The tendency to search for, remember, and favor information that supports what you already believe.
What is the sunk cost fallacy?|Continuing to invest time or money in something solely because of what you already spent, rather than future value.
What is the Dunning-Kruger effect?|A pattern where beginners overestimate their skill in an area while experts sometimes underestimate how unusual their knowledge is.
What is Occam's razor?|A guideline suggesting that when competing explanations fit the facts equally well, prefer the one requiring fewer extra assumptions.
What is the prisoner's dilemma?|A game-theory scenario showing why two rational players might fail to cooperate even when cooperation would benefit both.
What is opportunity cost?|The value of the next-best alternative you give up whenever you choose one option over another.
What is supply and demand?|The basic economic relationship where prices tend to rise when buyers want more than is available and fall when supply exceeds demand.
What is GDP?|Gross Domestic Product, the total market value of all final goods and services produced inside a country over a given period.
What is the difference between a metaphor and a simile?|A simile compares two things using 'like' or 'as'; a metaphor states that one thing directly is another.
What is an oxymoron?|A figure of speech pairing two contradictory words together, such as 'deafening silence' or 'bittersweet'.
What is alliteration?|Repeating the same initial consonant sound across nearby words for rhythm or emphasis.
What is a palindrome?|A word, phrase, or number that reads the exact same forward and backward, like 'radar' or 'level'.
What is an anagram?|A word or phrase formed by rearranging all the letters of another word, like 'listen' and 'silent'.
What is the Oxford comma?|The optional final comma placed before 'and' or 'or' in a list of three or more items to avoid ambiguity.
What is active voice in writing?|Structuring a sentence so the subject performs the action directly, which usually reads clearer and tighter than passive voice.
What does 'et cetera' literally mean in Latin?|It means 'and the rest' or 'and so forth'.
What does 'status quo' mean?|The existing state of affairs, especially regarding current social or political conditions.
What does 'pro bono' mean?|Professional work, often legal or medical, done voluntarily and free of charge for the public good.
What does 'caveat emptor' mean?|Latin for 'let the buyer beware', reminding buyers to inspect quality before purchasing.
What does 'prima facie' mean?|At first glance, or accepted as correct until proven otherwise.
What is a syllogism?|A logical argument that draws a conclusion from two stated premises, such as all mammals are warm-blooded and whales are mammals.
What is a straw man fallacy?|Misrepresenting someone's argument as weaker or more extreme than it really is so it's easier to attack.
What is an ad hominem argument?|Attacking the person making a claim instead of addressing the substance of the claim itself.
"""

# ---------------------------------------------------------------------------
# 18. Antonyms & Word Nuance: Word | Opposite | Quick Use
# ---------------------------------------------------------------------------
_WORD_PAIRS = """
abundant|scarce|fresh water is abundant in the mountains but scarce in arid basins
ancient|modern|ancient stone bridges stand beside modern glass offices
artificial|natural|natural light flatters colors differently than artificial bulbs
ascend|descend|hikers ascend early in the morning and descend before dusk
bold|timid|a bold plan moves quickly where a timid one hesitates
brief|lengthy|keep your opening brief instead of giving a lengthy speech
brittle|flexible|dry twigs are brittle while green branches stay flexible
calm|frantic|staying calm helps more than making frantic last-minute changes
candid|evasive|a candid answer saves time compared with an evasive reply
cautious|reckless|cautious drivers leave plenty of space while reckless ones tailgate
cheap|expensive|a cheap tool can become expensive if you have to replace it twice
clear|murky|the creek ran clear until heavy rain turned it murky
coarse|fine|coarse sea salt crunches while fine salt dissolves right away
compact|bulky|a compact charger fits in a coat pocket unlike a bulky brick
complex|simple|the engine inside is complex even though the dashboard looks simple
concise|wordy|a concise summary cuts out wordy filler
confident|uncertain|she sounded confident on the basics even if uncertain about the deadline
constant|sporadic|constant drizzle soaked the trail more than sporadic showers
courteous|rude|a courteous note usually opens more doors than a rude demand
crisp|soggy|fresh toast stays crisp until steam makes it soggy
dense|sparse|pine trees grow dense in the valley and sparse near the ridge
diligent|lazy|diligent review catches bugs that a lazy glance misses
dim|bright|the hallway bulb was dim compared with the bright kitchen skylight
distant|nearby|distant thunder warned us before the nearby clouds broke
dry|humid|dry desert air cools fast at night unlike humid coastal air
eager|reluctant|the team was eager to prototype yet reluctant to ship untested code
early|late|arriving early leaves buffer time when trains run late
empty|full|swap the empty kettle for the full pitcher
expand|shrink|metals expand when heated and shrink as they cool
exterior|interior|paint the exterior trim with weatherproof coat and the interior matte
faint|loud|a faint hum grew loud as the fan sped up
familiar|unfamiliar|walking an unfamiliar trail feels slower than a familiar loop
fertile|barren|river valleys stay fertile while high salt flats remain barren
fierce|gentle|a fierce gale calmed into a gentle breeze by sunrise
firm|soft|choose a firm avocado if you want to slice it later in the week
flawed|flawless|even a flawed draft beats a blank page waiting to be flawless
fragile|sturdy|pack fragile glassware inside a sturdy crate
frank|secretive|a frank conversation cleared up what secretive emails hid
fresh|stale|fresh coffee smells lively while stale grounds taste flat
frequent|rare|summer squalls are frequent here, though winter snow is rare
generous|stingy|a generous tip rewards great service more than a stingy one
genuine|fake|inspect the stitching to tell genuine leather from fake vinyl
gloomy|cheerful|a cheerful yellow coat stood out against the gloomy fog
graceful|clumsy|swans look graceful on water and clumsy on gravel
gradual|abrupt|a gradual slope is easier to bike than an abrupt climb
harsh|mild|harsh winter frost gave way to a mild spring morning
hasty|deliberate|hasty edits cause typos that deliberate proofreading avoids
hollow|solid|tap the wall to tell hollow drywall from a solid stud
hostile|friendly|a friendly greeting eased a potentially hostile debate
humble|arrogant|humble experts admit what they don't know while arrogant ones guess
idle|busy|the printer sat idle all morning before getting busy at noon
include|exclude|make sure the export includes headers and excludes blank rows
increase|decrease|opening the vent will decrease humidity and increase airflow
innocent|guilty|the jury weighs evidence carefully before calling anyone guilty or innocent
keen|indifferent|she was keen on woodworking while her brother stayed indifferent
lenient|strict|a strict deadline leaves less room than a lenient window
lively|sluggish|a short walk turned a sluggish afternoon lively again
lofty|modest|break a lofty ambition into modest daily milestones
loose|tight|check if the bolt is loose and give it a tight turn
major|minor|fix the major leak first and patch the minor scratches later
"""


def _norm(text: str) -> str:
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def _order_key(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()


def _num_words(n: int) -> str:
    ones = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    ]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    if n < 0:
        return "minus " + _num_words(-n)
    if n < 20:
        return ones[n]
    if n < 100:
        t, r = divmod(n, 10)
        return tens[t] if r == 0 else f"{tens[t]}-{ones[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{ones[h]} hundred" if r == 0 else f"{ones[h]} hundred {_num_words(r)}"
    return str(n)


def _generate_all_raw_pairs() -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []

    # 1. Comparisons (varied phrasings)
    comp_phrasings = (
        "What's the difference between {a} and {b}?",
        "How do {a} and {b} differ?",
        "Can you explain how {a} differs from {b}?",
        "Briefly, what separates {a} from {b}?",
    )
    for i, line in enumerate(_COMPARISONS.strip().splitlines()):
        a, b, ans = line.split("|")
        pairs.append((comp_phrasings[i % len(comp_phrasings)].format(a=a, b=b), ans))

    # 2. World Geography (~370 pairs across 93 countries × 4 angles)
    for i, line in enumerate(_COUNTRIES.strip().splitlines()):
        country, capital, continent, currency, feature = line.split("|")
        cap_q = (
            f"What's the capital of {country}?",
            f"Which city is the capital of {country}?",
            f"Name the capital city of {country}.",
        )[i % 3]
        pairs.append((cap_q, f"{capital} is the capital of {country}."))

        cur_q = (
            f"What currency is used in {country}?",
            f"Which currency do people use in {country}?",
        )[i % 2]
        pairs.append((cur_q, f"{country} uses {currency}."))

        cont_q = (
            f"Which continent is {country} in?",
            f"What part of the world is {country} located in?",
        )[i % 2]
        pairs.append((cont_q, f"{country} is in {continent}."))

        feat_q = (
            f"Which country is home to {feature}?",
            f"Where would you travel to see {feature}?",
        )[i % 2]
        pairs.append((feat_q, f"You'll find {feature} in {country}."))

    # 3. Direct knowledge QA
    for line in _KNOWLEDGE_QA.strip().splitlines():
        q, a = line.split("|")
        pairs.append((q, a))

    # 4. Vocabulary (2 questions per word = 100 pairs)
    for line in _VOCAB.strip().splitlines():
        word, meaning, example = line.split("|")
        pairs.append((f"What does the word {word} mean?", f"{word.capitalize()} means {meaning}."))
        pairs.append((f"Give me an example sentence using the word {word}.", example))

    # 5. Idioms
    for i, line in enumerate(_IDIOMS.strip().splitlines()):
        idiom, meaning = line.split("|")
        q = (
            f"What does the idiom '{idiom}' mean?",
            f"When someone says '{idiom}', what do they mean?",
        )[i % 2]
        pairs.append((q, f"It means to {meaning}." if not meaning.startswith(("be ", "it ", "something ", "happening ", "feeling ", "facing ", "sharing ", "still ", "even ")) else f"It means {meaning}."))

    # 6. Foreign phrases
    for i, line in enumerate(_FOREIGN_PHRASES.strip().splitlines()):
        lang, eng, phrase = line.split("|")
        q = (
            f"How do you say '{eng}' in {lang}?",
            f"What is the {lang} phrase for '{eng}'?",
        )[i % 2]
        pairs.append((q, f"In {lang}, you say {phrase}."))

    # 7. Extra structured facts (2 angles each)
    for line in _EXTRA_FACTS.strip().splitlines():
        name, clue, detail = line.split("|")
        pairs.append((f"What is {name} known for?", f"{name} is {clue}."))
        pairs.append((f"Share one quick fact about {name}.", detail))

    # 7b. Chemical Elements (~180 pairs across 60 elements × 3 angles)
    for i, line in enumerate(_ELEMENTS.strip().splitlines()):
        el, sym, num, desc = line.split("|")
        q_sym = (
            f"What is the chemical symbol for {el}?",
            f"Which element symbol represents {el}?",
        )[i % 2]
        pairs.append((q_sym, f"The chemical symbol for {el} is {sym}."))
        pairs.append((f"What is the atomic number of {el}?", f"{el} has atomic number {num}."))
        pairs.append((f"What is the element {el} known or used for?", f"{el} is {desc}."))

    # 7c. US States (~150 pairs across 50 states × 3 angles)
    for i, line in enumerate(_US_STATES.strip().splitlines()):
        state, cap, region, feat = line.split("|")
        q_cap = (
            f"What is the capital of {state}?",
            f"Which city serves as the capital of {state}?",
        )[i % 2]
        pairs.append((q_cap, f"{cap} is the capital of {state}."))
        pairs.append((f"What region of the United States is {state} in?", f"{state} is in {region}."))
        pairs.append((f"Name something notable about {state}.", f"{state} is known for {feat}."))

    # 7d. World Cities (~110 pairs across 55 cities × 2 angles)
    for i, line in enumerate(_WORLD_CITIES.strip().splitlines()):
        city, country, feat = line.split("|")
        q_c = (
            f"Which country is {city} located in?",
            f"Where in the world is the city of {city}?",
        )[i % 2]
        pairs.append((q_c, f"{city} is in {country}."))
        pairs.append((f"What is the city of {city} famous for?", f"{city} is known for {feat}."))

    # 7e. Notable Figures (~120 pairs across 60 figures × 2 angles)
    for i, line in enumerate(_NOTABLE_FIGURES.strip().splitlines()):
        person, field, ach = line.split("|")
        pairs.append((f"What field was {person} famous in?", f"{person} is renowned in {field}."))
        q_a = (
            f"What is {person} best remembered for?",
            f"What major contribution did {person} make?",
        )[i % 2]
        pairs.append((q_a, f"{person} is remembered for {ach}."))

    # 7f. Animals & Nature (~90 pairs across 45 species × 2 angles)
    for line in _ANIMALS.strip().splitlines():
        animal, habitat, trait = line.split("|")
        cap_a = animal[0].upper() + animal[1:]
        pairs.append((f"Where does {animal} live?", f"{cap_a} lives in {habitat}."))
        pairs.append((f"What is a standout fact about {animal}?", f"For {animal}, {trait}."))

    # 7g. Food & Cooking (~80 pairs across 40 entries × 2 angles)
    for line in _FOOD_AND_COOKING.strip().splitlines():
        item, origin, desc = line.split("|")
        cap_i = item[0].upper() + item[1:]
        pairs.append((f"What is {item} in cooking?", f"{cap_i} is {desc}."))
        pairs.append((f"Where does {item} come from or belong in food?", f"{cap_i} is associated with {origin}."))

    # 7h. Tech & Computing (~90 pairs across 45 concepts × 2 angles)
    for line in _TECH_CONCEPTS.strip().splitlines():
        term, meaning, role = line.split("|")
        pairs.append((f"In computing, what is {term}?", f"{term} stands for or refers to {meaning}."))
        pairs.append((f"What is {term} used for in practice?", f"{term} is used for {role}."))

    # 7i. Space, Earth & Weather (~50 pairs across 25 topics × 2 angles)
    for line in _SPACE_AND_EARTH.strip().splitlines():
        topic, what, detail = line.split("|")
        cap_t = topic[0].upper() + topic[1:]
        pairs.append((f"What is {topic}?", f"{cap_t} is {what}."))
        pairs.append((f"Tell me one interesting detail about {topic}.", f"About {topic}: {detail}."))

    # 7j. Sports, Music & Games (~52 pairs across 26 entries × 2 angles)
    for line in _SPORTS_AND_MUSIC.strip().splitlines():
        subj, cat, desc = line.split("|")
        pairs.append((f"In {cat}, what does {subj} mean?", f"In {cat}, {subj} means {desc}."))
        pairs.append((f"Explain {subj} briefly.", f"{subj.capitalize()} is {desc}."))

    # 7k. Everyday Practical, Health, Finance & Science Q&A (~100 pairs)
    for line in _EXTRA_PRACTICAL_QA.strip().splitlines():
        q, a = line.split("|")
        pairs.append((q, a))

    # 7l. Antonyms & Word Nuance (~120 pairs across 60 word pairs × 2 angles)
    for line in _WORD_PAIRS.strip().splitlines():
        w1, w2, example = line.split("|")
        pairs.append((f"What is an antonym for the word {w1}?", f"A common opposite of {w1} is {w2}."))
        pairs.append((f"What is the opposite of {w2}?", f"An opposite of {w2} is {w1}. For example: {example}."))

    # 7m. Roman numerals (1..100, clean bidirectional spoken lookups = 150 pairs)
    def _to_roman(n: int) -> str:
        vals = [(100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
        out = []
        for v, sym in vals:
            while n >= v:
                out.append(sym)
                n -= v
        return "".join(out)

    for n in range(4, 101):
        rom = _to_roman(n)
        pairs.append((f"How do you write {n} in Roman numerals?", f"In Roman numerals, {n} is written as {rom}."))
        if n >= 11 and n % 2 == 1:
            pairs.append((f"What number does the Roman numeral {rom} represent?", f"The Roman numeral {rom} equals {n}."))

    # 7n. Clean everyday mental division, doubling, halving, and squares (~1,500 pairs)
    for div in range(2, 13):
        for quot in range(4, 36):
            num = div * quot
            if (div + quot) % 2 != 0:
                continue
            q_tpl = (
                f"What is {num} divided by {div}?",
                f"How many times does {div} go into {num}?",
            )[quot % 2]
            pairs.append((q_tpl, f"{num} divided by {div} is {quot}."))

    for n in range(11, 46):
        pairs.append((f"What is {n} squared?", f"{n} squared is {n * n}."))
        pairs.append((f"What is the square root of {n * n}?", f"The square root of {n * n} is {n}."))

    for n in range(14, 240, 2):
        pairs.append((f"What is half of {n}?", f"Half of {n} is {n // 2}."))
    for n in range(13, 180, 2):
        pairs.append((f"What is double {n}?", f"Double {n} is {n * 2}."))

    # 7o. Simple fraction / percent equivalents (~80 pairs)
    fracs = [
        ("one half", "50 percent", "0.5"),
        ("one quarter", "25 percent", "0.25"),
        ("three quarters", "75 percent", "0.75"),
        ("one fifth", "20 percent", "0.2"),
        ("two fifths", "40 percent", "0.4"),
        ("three fifths", "60 percent", "0.6"),
        ("four fifths", "80 percent", "0.8"),
        ("one eighth", "12.5 percent", "0.125"),
        ("three eighths", "37.5 percent", "0.375"),
        ("five eighths", "62.5 percent", "0.625"),
        ("seven eighths", "87.5 percent", "0.875"),
        ("one tenth", "10 percent", "0.1"),
        ("three tenths", "30 percent", "0.3"),
        ("seven tenths", "70 percent", "0.7"),
        ("nine tenths", "90 percent", "0.9"),
        ("one third", "about 33.3 percent", "about 0.333"),
        ("two thirds", "about 66.7 percent", "about 0.667"),
        ("one twentieth", "5 percent", "0.05"),
    ]
    for name, pct_str, dec_str in fracs:
        pairs.append((f"What is {name} as a percentage?", f"{name.capitalize()} is {pct_str}."))
        pairs.append((f"What is {name} written as a decimal?", f"{name.capitalize()} as a decimal is {dec_str}."))

    # 7p. Clean cooking & everyday unit conversions (~160 pairs)
    for cups in range(2, 18):
        pairs.append((f"How many tablespoons are in {cups} cups?", f"{cups} cups is {cups * 16} tablespoons."))
    for liters in range(2, 26):
        pairs.append((f"How many milliliters are in {liters} liters?", f"{liters} liters is {liters * 1000} milliliters."))
    for lbs in range(2, 26):
        pairs.append((f"How many ounces are in {lbs} pounds?", f"{lbs} pounds is {lbs * 16} ounces."))
    for days_n in range(2, 16):
        pairs.append((f"How many hours are in {days_n} days?", f"{days_n} days is {days_n * 24} hours."))
    for mins_n in range(2, 32):
        pairs.append((f"How many seconds are in {mins_n} minutes?", f"{mins_n} minutes is {mins_n * 60} seconds."))
    for km_n in range(2, 32):
        pairs.append((f"How many meters are in {km_n} kilometers?", f"{km_n} kilometers is {km_n * 1000} meters."))
    for years_n in range(2, 22):
        pairs.append((f"How many months are in {years_n} years?", f"{years_n} years is {years_n * 12} months."))
    for quarters_n in range(2, 26):
        pairs.append((f"How many cents are in {quarters_n} quarters?", f"{quarters_n} quarters is {quarters_n * 25} cents."))

    # 7q. Simple time-zone offsets (clean city pairs, ~96 pairs)
    tz_pairs = [
        ("New York", "London", 5),
        ("San Francisco", "New York", 3),
        ("Chicago", "London", 6),
        ("London", "Tokyo", 9),
        ("New York", "Paris", 6),
        ("Los Angeles", "Chicago", 2),
        ("London", "Dubai", 4),
        ("Paris", "Tokyo", 8),
    ]
    for src_city, dst_city, diff in tz_pairs:
        for h in range(7, 19):
            dst_h = (h + diff) % 24
            src_lbl = f"{h if h <= 12 else h - 12} {'AM' if h < 12 else 'PM'}"
            dst_lbl = f"{12 if dst_h % 12 == 0 else dst_h % 12} {'AM' if dst_h < 12 else 'PM'}"
            pairs.append((
                f"When it's {src_lbl} in {src_city}, what time is it in {dst_city} assuming a {diff}-hour difference?",
                f"With {dst_city} {diff} hours ahead, it's {dst_lbl} there.",
            ))

    # 7r. Reverse knowledge lookups (capital -> country/state, symbol -> element)
    for line in _COUNTRIES.strip().splitlines():
        country, capital, continent, currency, feature = line.split("|")
        pairs.append((f"{capital} is the capital of which country?", f"{capital} is the capital of {country}."))
    for line in _US_STATES.strip().splitlines():
        state, cap, region, feat = line.split("|")
        pairs.append((f"{cap} is the capital of which U.S. state?", f"{cap} is the capital of {state}."))
    for line in _ELEMENTS.strip().splitlines():
        el, sym, num, desc = line.split("|")
        pairs.append((f"Which chemical element has the symbol {sym}?", f"The symbol {sym} stands for {el}."))
    for line in _WORLD_CITIES.strip().splitlines():
        city, country, feat = line.split("|")
        pairs.append((f"Which city in {country} is famous for {feat}?", f"That's {city}."))
    for line in _NOTABLE_FIGURES.strip().splitlines():
        person, field, ach = line.split("|")
        pairs.append((f"Who in {field} is known for {ach}?", f"That's {person}."))

    # 7s. Calendar, months & recipe scaling (~350 pairs)
    months = [
        ("January", 31, 1), ("February", 28, 2), ("March", 31, 3), ("April", 30, 4),
        ("May", 31, 5), ("June", 30, 6), ("July", 31, 7), ("August", 31, 8),
        ("September", 30, 9), ("October", 31, 10), ("November", 30, 11), ("December", 31, 12),
    ]
    for m_name, m_days, m_num in months:
        pairs.append((f"How many days are in {m_name} in a regular year?", f"{m_name} has {m_days} days."))
        pairs.append((f"What month number of the year is {m_name}?", f"{m_name} is month number {m_num}."))
        for ahead in (1, 2, 3, 4, 5, 6, 7, 8):
            nxt = months[(m_num - 1 + ahead) % 12][0]
            pairs.append((
                f"If it is {m_name} now, what month will it be {ahead} {'month' if ahead == 1 else 'months'} later?",
                f"{ahead} {'month' if ahead == 1 else 'months'} after {m_name} is {nxt}.",
            ))

    recipe_items = [
        ("cups of flour", 2), ("tablespoons of olive oil", 3), ("teaspoons of cinnamon", 2),
        ("cloves of garlic", 4), ("grams of butter", 50), ("milliliters of milk", 120),
        ("ounces of oats", 6), ("eggs", 3), ("cups of broth", 4), ("grams of sugar", 75),
        ("tablespoons of soy sauce", 2), ("grams of rice", 150), ("slices of ginger", 4),
        ("cups of spinach", 3), ("teaspoons of baking powder", 2),
    ]
    for item_lbl, base_amt in recipe_items:
        for mult_name, mult in (("double", 2), ("triple", 3), ("quadruple", 4), ("make five batches of", 5)):
            pairs.append((
                f"A recipe calls for {base_amt} {item_lbl}. How much do you need if you {mult_name} it?",
                f"You'll need {base_amt * mult} {item_lbl}.",
            ))

    # 7t. Clean everyday unit conversions (cm/mm, GB/MB, hours-between, simple 3-item totals)
    for cm_n in range(2, 52):
        pairs.append((f"How many millimeters are in {cm_n} centimeters?", f"{cm_n} centimeters is {cm_n * 10} millimeters."))
    for gb_n in range(2, 42):
        pairs.append((f"Roughly how many megabytes are in {gb_n} gigabytes in decimal units?", f"In decimal units, {gb_n} gigabytes is {gb_n * 1000} megabytes."))
    for dec_n in range(2, 32):
        pairs.append((f"How many years are in {dec_n} decades?", f"{dec_n} decades is {dec_n * 10} years."))
    for pt_n in range(2, 26):
        pairs.append((f"How many cups are in {pt_n} U.S. pints?", f"{pt_n} U.S. pints is {pt_n * 2} cups."))
    for qt_n in range(2, 26):
        pairs.append((f"How many cups are in {qt_n} U.S. quarts?", f"{qt_n} U.S. quarts is {qt_n * 4} cups."))
    for gal_n in range(2, 26):
        pairs.append((f"How many quarts are in {gal_n} U.S. gallons?", f"{gal_n} U.S. gallons is {gal_n * 4} quarts."))
    for a in range(5, 45, 3):
        for b in range(6, 36, 4):
            c = ((a + b) % 19) + 4
            pairs.append((
                f"What do {a}, {b}, and {c} add up to?",
                f"Together, {a}, {b}, and {c} add up to {a + b + c}.",
            ))

    # 8. Clean everyday quantitative & practical reasoning (small, realistic numbers only!)
    # 8a. Celsius <-> Fahrenheit for everyday temperatures (-20C to 45C, step 5 = 14 pairs + intermediate)
    for c in range(-20, 50, 5):
        f_val = c * 9 // 5 + 32
        pairs.append((f"What is {c} degrees Celsius in Fahrenheit?", f"{c} degrees Celsius is {f_val} degrees Fahrenheit."))
        pairs.append((f"Convert {f_val} degrees Fahrenheit to Celsius.", f"{f_val} degrees Fahrenheit is {c} degrees Celsius."))

    # 8b. Clock elapsed time (clean 15-min / 30-min / 45-min intervals, ~600 pairs)
    clock_h = ["eight", "nine", "ten", "eleven", "twelve", "one", "two", "three", "four", "five", "six", "seven"]
    mins_lbl = {0: "o'clock", 15: "fifteen", 30: "thirty", 45: "forty-five"}
    idx = 0
    for start_idx in range(len(clock_h)):
        for start_m in (0, 15, 30, 45):
            for dur_m in (20, 30, 45, 60, 75, 90, 105, 120, 135, 150, 180):
                if (start_idx * 5 + start_m + dur_m) % 2 != 0:
                    continue
                total_start = start_idx * 60 + start_m
                total_end = total_start + dur_m
                end_idx = (total_end // 60) % 12
                end_m = total_end % 60
                s_str = f"{clock_h[start_idx]} {mins_lbl[start_m]}" if start_m else f"{clock_h[start_idx]} o'clock"
                e_str = (
                    f"{clock_h[end_idx]} {mins_lbl[end_m]}"
                    if end_m in mins_lbl and end_m != 0
                    else (f"{clock_h[end_idx]} o'clock" if end_m == 0 else f"{clock_h[end_idx]} {_num_words(end_m)}")
                )
                hrs, rem = divmod(dur_m, 60)
                if hrs == 0:
                    dur_str = f"{_num_words(rem)} minutes"
                elif rem == 0:
                    dur_str = f"{_num_words(hrs)} {'hour' if hrs == 1 else 'hours'}"
                else:
                    dur_str = f"{_num_words(hrs)} {'hour' if hrs == 1 else 'hours'} and {_num_words(rem)} minutes"
                q_tpl = (
                    f"If a meeting starts at {s_str} and runs for {dur_str}, when does it end?",
                    f"Suppose a train leaves at {s_str} and the ride takes {dur_str}. What time do you arrive?",
                    f"My timer starts at {s_str} for {dur_str}. When will it go off?",
                    f"A workshop begins at {s_str} and lasts {dur_str}. What time does it wrap up?",
                )[idx % 4]
                pairs.append((q_tpl, f"It ends at {e_str}." if idx % 2 == 0 else f"That puts you at {e_str}."))
                idx += 1

    # 8c. Day-of-week arithmetic (~210 pairs)
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    for d_i, day in enumerate(days):
        for offset in range(2, 32):
            target = days[(d_i + offset) % 7]
            q = (
                f"If today is {day}, what day of the week is {offset} days from now?",
                f"Starting on {day}, which day do you land on {offset} days later?",
                f"Counting {offset} days forward from {day} lands on which day?",
            )[(d_i + offset) % 3]
            pairs.append((q, f"{offset} days after {day} is {target}."))

    # 8d. Simple everyday percentages & discounts (~450 pairs)
    pct_items = ("a jacket", "a backpack", "a lamp", "a keyboard", "a pair of shoes", "a coffee grinder", "a desk chair", "a sweater")
    for pct in (10, 15, 20, 25, 30, 40, 50):
        for base_price in range(20, 260, 10):
            if (base_price * pct) % 100 != 0:
                continue
            disc = base_price * pct // 100
            final = base_price - disc
            item = pct_items[(base_price // 10 + pct) % len(pct_items)]
            pairs.append((
                f"What is {pct} percent off a {base_price}-dollar price on {item}?",
                f"That takes {disc} dollars off, bringing it to {final} dollars.",
            ))
            if pct in (10, 15, 20) and base_price <= 180:
                tip = base_price * pct // 100
                pairs.append((
                    f"How much is a {pct} percent tip on a {base_price}-dollar dinner bill?",
                    f"A {pct} percent tip on {base_price} dollars is {tip} dollars, making {base_price + tip} total.",
                ))

    # 8e. Simple bill splitting (~300 pairs)
    for people in (2, 3, 4, 5, 6, 8, 10):
        for each in range(5, 52):
            total = people * each
            if (people + each) % 2 != 0:
                continue
            q = (
                f"If {people} friends split a {total}-dollar bill evenly, how much does each person pay?",
                f"Splitting {total} dollars evenly among {people} people comes to how much each?",
            )[each % 2]
            pairs.append((q, f"Each person pays {each} dollars."))

    # 8f. Small everyday unit conversions (~320 pairs)
    for meters in range(2, 52):
        pairs.append((f"How many centimeters are in {meters} meters?", f"{meters} meters is {meters * 100} centimeters."))
    for kg in range(2, 42):
        pairs.append((f"How many grams are in {kg} kilograms?", f"{kg} kilograms is {kg * 1000} grams."))
    for hours in range(2, 25):
        pairs.append((f"How many minutes are in {hours} hours?", f"{hours} hours is {hours * 60} minutes."))
    for feet in range(2, 36):
        pairs.append((f"How many inches are in {feet} feet?", f"{feet} feet is {feet * 12} inches."))
    for yards in range(2, 36):
        pairs.append((f"How many feet are in {yards} yards?", f"{yards} yards is {yards * 3} feet."))
    for weeks in range(2, 32):
        pairs.append((f"How many days are in {weeks} weeks?", f"{weeks} weeks is {weeks * 7} days."))
    for dozen in range(2, 22):
        pairs.append((f"How many items are in {dozen} dozen?", f"{dozen} dozen is {dozen * 12} items."))
    for tbs in range(2, 22):
        pairs.append((f"How many teaspoons are in {tbs} tablespoons?", f"{tbs} tablespoons is {tbs * 3} teaspoons."))

    # 8g. Clean travel speed / distance / time (~250 pairs)
    for speed in (25, 30, 40, 45, 50, 60, 70, 75, 80, 90):
        for hrs in (2, 3, 4, 5, 6):
            dist = speed * hrs
            pairs.append((
                f"Driving at {speed} miles per hour for {hrs} hours covers how many miles?",
                f"You'd cover {dist} miles.",
            ))
            pairs.append((
                f"At {speed} kilometers per hour, how long does a {dist}-kilometer trip take?",
                f"It takes {hrs} hours at that steady pace.",
            ))

    # 8h. Clean mental arithmetic with everyday small numbers (~2,400 pairs, zero huge numbers!)
    # Addition (two 2-digit numbers)
    for a in range(13, 98, 2):
        for b in range(11, 89, 4):
            s = a + b
            q_tpl = (
                f"What is {a} plus {b}?",
                f"Quick check: what do {a} and {b} add up to?",
                f"If you combine {a} and {b}, what total do you get?",
            )[(a + b) % 3]
            pairs.append((q_tpl, f"{a} plus {b} is {s}."))

    # Subtraction (clean 2-digit / small 3-digit)
    for a in range(42, 198, 3):
        for b in range(11, 41, 3):
            d = a - b
            q_tpl = (
                f"What is {a} minus {b}?",
                f"If you take {b} away from {a}, how much is left?",
            )[(a + b) % 2]
            pairs.append((q_tpl, f"{a} minus {b} leaves {d}."))

    # Small multiplication (single × 2-digit or teen × teen, product <= 450)
    for a in range(3, 21):
        for b in range(4, 29):
            if a >= b or a * b > 450:
                continue
            p = a * b
            q_tpl = (
                f"What is {a} times {b}?",
                f"If you multiply {a} by {b}, what do you get?",
            )[(a + b) % 2]
            pairs.append((q_tpl, f"{a} times {b} is {p}."))

    # Averages of two even-summed numbers (~300 pairs)
    for a in range(10, 80, 4):
        for b in range(a + 6, 98, 6):
            if (a + b) % 2 != 0:
                continue
            avg = (a + b) // 2
            pairs.append((
                f"What is the average of {a} and {b}?",
                f"The average of {a} and {b} is {avg}.",
            ))

    # Rectangle perimeter & area (~240 pairs)
    for w in range(3, 20):
        for h in range(w + 1, 22):
            if (w + h) % 2 != 0:
                continue
            pairs.append((
                f"What is the area of a room that is {w} meters by {h} meters?",
                f"Its area is {w * h} square meters.",
            ))
            pairs.append((
                f"What is the perimeter of a garden {w} meters wide and {h} meters long?",
                f"The perimeter is {2 * (w + h)} meters.",
            ))

    # 8i. Everyday change / budget arithmetic (~250 pairs)
    for paid in (20, 50, 100):
        for cost in range(3, paid - 2, 2):
            if (paid + cost) % 2 != 0:
                continue
            change = paid - cost
            pairs.append((
                f"If something costs {cost} dollars and you pay with a {paid}-dollar bill, how much change should you get?",
                f"You should get {change} dollars back in change.",
            ))

    return pairs


_FROZEN_EVAL_V1_EXCLUSIONS = (
    # Exact and embedded questions from frozen eval_v1 (zero train/eval contamination)
    "How many bones are in the adult human body?",
    "How many centimeters are in a meter?",
    "How many sides does a hexagon have?",
    "How many sides does an octagon have?",
    "How many minutes are in half an hour?",
    "In which city is the Colosseum located?",
    "What does CPU stand for?",
    "What is 9 times 6?",
    "What is nine times six?",
    "What is 11 times 7?",
    "What is 7 times 8?",
    "What is 8 times 8?",
    "What is 7 times 4?",
    "What is 9 times 3?",
    "What is 19 minus 7?",
    "What is 11 plus 6?",
    "What is 72 divided by 8?",
    "What is seventy-two divided by eight?",
    "What is 36 divided by 6?",
    "What is 50 divided by 10?",
    "What is the capital of Norway?",
    "What is the capital of Portugal?",
    "What is the capital of Switzerland?",
    "What is the capital of Morocco?",
    "What is the capital of Denmark?",
    "What is the capital of Chile?",
    "What is the capital of Kenya?",
    "What is the capital of Austria?",
    "What is the capital of Finland?",
    "What is the chemical symbol for sodium?",
    "What is the chemical symbol for potassium?",
    "What is the chemical symbol for iron?",
    "What is the past tense of the verb swim?",
    "What is the square root of 144?",
    "What is the square root of one hundred forty-four?",
    "What is the square root of 49?",
    "What is the opposite of dark?",
    "What is the opposite of loud?",
    "Which blood type is the universal red cell donor?",
    "Which planet is the largest in our solar system?",
    "Which season follows summer?",
    "Who wrote The Odyssey?",
    "Give me a synonym for fast.",
)


def _excluded_questions() -> set[str]:
    excluded: set[str] = {_norm(q) for q in _FROZEN_EVAL_V1_EXCLUSIONS}
    for split in ("eval", "train"):
        for q, _ in v3_bank.qa_pairs(split):
            excluded.add(_norm(q))
    for q, _ in v2.EVAL_QA:
        excluded.add(_norm(q))
    for q, _ in v2.TRAIN_QA:
        excluded.add(_norm(q))
    return excluded


@lru_cache(maxsize=1)
def _v4_pools() -> dict[str, tuple[tuple[str, str], ...]]:
    excluded = _excluded_questions()
    # Include v3 replay pairs in our v4 replay pool (already strictly disjoint from v3/v1 audio & eval!)
    replay_pool: list[tuple[str, str]] = []
    replay_seen: set[str] = set()
    for q, a in v3_bank.qa_pairs("replay"):
        nq = _norm(q)
        if nq not in excluded and nq not in replay_seen:
            replay_seen.add(nq)
            replay_pool.append((q, a))

    seen_q: set[str] = set(excluded) | replay_seen
    unique_new: list[tuple[str, str]] = []

    for q, a in _generate_all_raw_pairs():
        nq = _norm(q)
        na = _norm(a)
        if not nq or not na or nq in seen_q:
            continue
        seen_q.add(nq)
        unique_new.append((q, a))

    # Deterministic shuffle via SHA-256
    unique_new.sort(key=lambda pair: _order_key(pair[0]))

    # Reserve 1,110 total for text_replay; rest for new audio QA (>= 6,000 unique)
    needed_extra_replay = max(0, 1110 - len(replay_pool))
    if len(unique_new) < needed_extra_replay + 6000:
        raise ValueError(
            f"QA bank v4 too small: {len(unique_new)} new pairs (need {needed_extra_replay + 6000})"
        )

    extra_replay = unique_new[:needed_extra_replay]
    audio_pool = unique_new[needed_extra_replay:]
    replay_pool.extend(extra_replay)
    replay_pool = replay_pool[:1110]

    # Final disjointness check between audio_pool and replay_pool
    audio_qs = {_norm(q) for q, _ in audio_pool}
    replay_qs = {_norm(q) for q, _ in replay_pool}
    if audio_qs & replay_qs:
        raise AssertionError("Overlap between v4 audio QA pool and text replay pool")

    return {
        "audio": tuple(audio_pool),
        "replay": tuple(replay_pool),
    }


def qa_pairs_v4(pool: str) -> list[tuple[str, str]]:
    """Return a fresh list of deterministic, split-disjoint CC0-1.0 QA pairs for v4."""
    if pool not in ("audio", "replay"):
        raise ValueError(f"Unknown v4 QA pool: {pool!r}")
    return list(_v4_pools()[pool])
