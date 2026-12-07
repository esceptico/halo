"""Original, offline QA examples for audio SFT. The wording may be reused without restriction."""

import hashlib
import re
import unicodedata
from functools import lru_cache

_SPLIT_SIZES = (("eval", 100), ("replay", 300), ("train", 1250))

_FACTS = """
Why do metal spoons and wooden spoons feel different at room temperature?|Metal carries heat away from your hand faster than wood does.
Can a shadow cast its own shadow?|No. A shadow is an area already receiving less light, not an object that blocks it.
What is a light-year a unit of?|Distance: how far light travels in a year in a vacuum.
Why do we see lightning before hearing its thunder?|Light reaches us much faster than sound does.
What causes the change in moon phases over a month?|As the Moon orbits Earth, we see different fractions of its sunlit half.
Is the Moon's far side always dark?|No. The far side gets sunlight as the Moon orbits, even though it mostly faces away from us.
What makes a rainbow's colors separate?|Water droplets bend different wavelengths by different amounts and reflect the light back toward you.
Why is sanding wood before painting useful?|It smooths rough spots and can give the paint a better surface to grip.
Why does wiping a lens with a sleeve risk scratches?|Dust or grit caught in the fabric can scrape the lens as you wipe.
Why can we see an empty glass even though it is transparent?|It reflects some light and bends light passing through it, especially at the edges.
How does a straw lift liquid?|You lower the air pressure in the straw, and the higher pressure over the drink pushes liquid up.
Why does an echo take longer in a big hall?|The sound travels farther to a reflecting surface and back to you.
What keeps the air inside a closed soccer ball under pressure?|Air molecules constantly collide with the inside of the ball.
Can a floating iceberg displace more water by weight than it weighs?|No. A freely floating iceberg displaces water equal to its own weight.
What makes an object sound higher when a string is tightened?|More tension lets the string vibrate at a higher frequency.
Why does a seesaw balance more easily with a heavier person closer to the pivot?|Moving the heavier person closer reduces their turning effect.
Why do shoes grip better on rough pavement than smooth ice?|Rough pavement usually provides more friction between the sole and the ground.
What happens to a compass near a strong magnet?|It can point along the magnet's local field instead of Earth's field.
When would I pick a bar chart over a line chart?|Use a bar chart to compare separate categories, such as book sales by genre.
Should I use the mean or median to describe a typical home price in a sample with a few mansions?|The median is usually more representative because extreme prices pull up the mean.
Can two different lists have the same average?|Yes. Two and eight average to five, and so do four and six.
What does a zero on a Celsius thermometer tell me about pure water?|At normal atmospheric pressure it is at the usual freezing point of pure water.
Why can't I tell how steep a map slope is from contour labels alone?|You need the horizontal spacing too; tightly packed contours mark a steeper slope.
What does a map legend explain?|It tells you what the map's colors, lines, and symbols mean.
If my recipe says fold rather than stir, what should I do with the spatula?|Sweep under the mixture and turn it over gently rather than beating it around the bowl.
Why rest bread on a rack instead of a flat plate?|Air can circulate beneath the loaf so steam doesn't soften the bottom crust as much.
What keeps oil and vinegar apart after a dressing sits for a while?|They don't readily mix, so their different densities let them separate into layers.
How does zest differ from juice in a lemon recipe?|Zest is the colored outer peel and brings aromatic oils; juice brings liquid and acidity.
What makes dough rise as baker's yeast grows?|The yeast gives off carbon dioxide, which forms bubbles trapped in the dough.
Why can a crowded tray leave vegetables wet instead of browned?|Moisture released by the vegetables gets trapped, making them steam rather than brown.
How can I toast sesame seeds more evenly in a skillet?|Keep them in one layer and stir often over moderate heat.
Why chill cookie dough before baking if it spreads too far?|Chilling firms the fat so it melts more slowly in the oven.
What is a roux made from?|A roux is flour cooked with fat, often butter, and used to thicken sauces.
What is the point of blanching green beans before adding them to a salad?|A quick cook and chill can leave them tender-crisp while keeping their green color.
How does whole grain differ from refined grain?|Whole grain retains the bran, germ, and endosperm; refining removes the bran and germ.
What should I do if I want to tell a friend I can't host without sounding annoyed?|Try, 'I can't host this week, but I'd still like to get together. Could we meet somewhere else?'
Can you phrase a reminder for somebody who borrowed my notebook?|How about, 'Could you bring my notebook when I see you tomorrow? I need it for class.'
How can I ask a coworker what they meant without pretending I understood?|Try, 'Could you give me an example? I want to make sure I've understood you.'
I sent the wrong attachment. What's a brief follow-up?|Say, 'Sorry, I attached the wrong file. Please use the one in this message instead.'
How do I say I'm running late without making excuses?|Try, 'I'm running about ten minutes late. Sorry for the delay; I'll let you know if that changes.'
Can you make the phrase 'that's not my problem' less dismissive?|Try, 'I can't take this on, but I can help you find the right person to ask.'
I need a polite way to ask a speaker to repeat the last sentence.|Say, 'Could you repeat that last sentence? I missed part of it.'
What's a low-pressure invitation to call when a friend has been having a rough week?|Try, 'I'm thinking of you. If a call would help, I'm around tonight, but there's no need to reply.'
How should I ask someone how to pronounce their name?|Use, 'Could you tell me how you pronounce your name? I'd like to get it right.'
What can I say instead of 'we already talked about this' in a meeting?|Try, 'We touched on this earlier. Is there a new detail we should consider?'
How can I start a note thanking a neighbor for watering my plants?|Try, 'Thanks for watering the plants while I was away. It was a relief knowing someone was looking after them.'
I need to turn down an invitation without giving a reason.|Say, 'Thanks for inviting me. I can't make it this time, but I hope you have a great evening.'
Can you give me a gentle way to end a phone call?|Try, 'I need to get going, but it was good to talk. Let's catch up again soon.'
How can I ask for a deadline when someone says to send something soon?|Ask, 'What day and time do you need this by? I want to plan around your deadline.'
My classmate contributed a useful idea. What should I say when I bring it up?|Say, 'This builds on the idea you raised about sharing the notes. Could we try it for the next session?'
I left two kinds of cereal in identical jars. What would help next time?|Put the cereal name on each jar as soon as you fill it, before moving on to the next one.
What do I do with a paper template that keeps sliding while I trace it?|Tape down a couple of corners with low-tack tape, working on a surface it won't damage.
Why take a photo of a desk before unplugging all the cables?|It's a reference showing which cable went into each port when you reconnect them.
When would I sew a test seam on a scrap of fabric?|Do it before sewing your actual piece if you need to check stitch length, tension, or how the fabric behaves.
What does basting mean when working on a garment?|It means using long temporary stitches to hold fabric in place before permanent sewing.
What does 'cut on the bias' mean for fabric?|It means cutting diagonally to the lengthwise and crosswise threads, usually at about forty-five degrees.
Why knot the end of thread before hand sewing?|The knot anchors the first stitch so the thread doesn't pull all the way through.
What's the difference between knitting and crochet?|Knitting typically holds several live loops on needles; crochet usually works one active loop at a time with a hook.
When can I change one word in a sentence to fix subject-verb agreement?|If the subject is right, change the verb to match it, as in 'the lamps glow' instead of 'the lamps glows.'
In 'They found a key under the bench,' where was the key?|It was under the bench.
What does a semicolon do between two independent clauses?|It joins two closely related clauses that could each stand as a sentence.
What is an oxymoron?|It is a compact pairing of seemingly contradictory words, such as 'deafening silence.'
How does a metaphor differ from a simile?|A simile makes the comparison explicit with words such as 'like' or 'as'; a metaphor presents one thing as another.
Why read a draft aloud before submitting it?|It helps you hear awkward rhythms, missing words, or sentences that are hard to follow.
What is foreshadowing in a story?|It is an earlier clue or detail that hints at something that will matter later.
How can a narrator be unreliable without lying on purpose?|They might misremember events or interpret them through a bias they don't recognize.
Can I start a sentence with 'and' in ordinary prose?|Yes. Starting a sentence with 'and' is acceptable when it helps the flow or emphasis.
What's the difference between an acronym and an initialism in the narrow sense?|An acronym is said as a word, while an initialism is said letter by letter.
Where does the apostrophe go for a coat belonging to one child?|Write 'the child's coat,' with the apostrophe before the s.
How does a hyphen help in the words 'small-business owner'?|It shows that 'small' describes the business rather than the owner.
Why would a poster use fewer fonts?|Fewer typefaces make it easier to create a clear visual hierarchy and keep the design consistent.
Why does a wide-angle photo include more of a room?|A wide-angle lens captures a wider field of view from the same position.
When does a straight horizon matter most in a photo?|Straighten it when a clear level feature, such as an ocean horizon, makes even a small tilt obvious.
What is an artifact in a museum context?|It is an object made or altered by people, often preserved for what it tells us about them.
What does a ceramic glaze do when fired?|It melts into a glassy coating that can add color, texture, and a less permeable surface.
What's negative space in a logo?|It's the open area around or inside the main shapes, which can itself convey a shape.
How does a musical duet differ from a trio?|A duet has two performers or parts, while a trio has three.
What does pizzicato tell a violinist to do?|Pluck the strings rather than playing them with the bow.
What is a rest on sheet music?|It's a symbol for a period of silence with a specified duration.
Is pitch the same as loudness?|No. Pitch describes how high or low a sound seems; loudness describes how strong it seems.
What information does a metronome give a musician?|It makes steady beats at a chosen tempo.
What is syncopation in music?|It's an emphasis on a normally weak beat or on a point between regular beats.
What does a capo do on a guitar?|It clamps the strings at a fret, raising their open pitches while letting you use familiar chord shapes.
What does subtitle timing affect in a video?|It determines when each caption appears and disappears relative to the sounds or speech it represents.
Why can't a CSV file itself store the color of a spreadsheet cell?|A CSV stores text values separated by delimiters, not cell formatting such as background colors.
What's the benefit of a read-only copy of a shared document?|People can look at the content without accidentally changing that copy.
When would I use a plain text file instead of a word processor document?|Use plain text when the content matters but fonts, page layout, and embedded images don't.
What is the point of alt text on an informative image?|It conveys the image's relevant information to people who can't view the image.
Why is sorting a spreadsheet by only one column sometimes a problem?|If the rest of each row doesn't move with it, values can end up attached to the wrong record.
When would an undo button not bring a deleted file back?|It may not help after the application closes or if the deletion isn't in that application's undo history.
How does a browser bookmark differ from saving the page offline?|A bookmark records where to find the page; saving offline keeps a local copy of content.
Does a ZIP archive always make files smaller?|No. Already compressed files may barely shrink, and a small archive can even grow because of overhead.
How could I compare two drafts without relying on memory?|Use a document comparison view or place them side by side and check one section at a time.
Why use a consistent naming scheme for exported photos?|It makes batches easier to sort and makes it easier to spot missing or duplicate files.
What's a practical way to improve the legibility of a printed notice?|Use large type, strong contrast, and enough space between lines to follow the text easily.
Can you have a precise measurement that isn't accurate?|Yes. Measurements can agree closely with one another while still being far from the true value.
Why should a survey offer 'not applicable' as an answer when appropriate?|Otherwise it can force someone to choose an answer that doesn't describe their situation.
Why compare a fertilizer trial with untreated plants?|Untreated plants give a baseline so you can separate the treatment's effect from ordinary growth.
What is a confounding variable in a simple experiment?|It's another variable that can influence the outcome and is related to the factor you're trying to study.
Why does a thermometer need time to settle when moved to another room?|It has to exchange heat with the new surroundings before it reflects their temperature.
What is an estimate rather than a measurement?|It's an approximate value based on available information instead of a direct reading.
What should I write down along with a number when measuring a table?|Record the unit and what you measured, such as length or width.
Can two objects have equal volumes and different masses?|Yes. Equal volumes of materials with different densities have different masses.
How can a plant lean toward one side of a window over time?|Its growing shoot can bend toward the direction from which the light comes.
What do deciduous trees do that evergreen trees don't do all at once each year?|Deciduous trees shed their leaves seasonally, while evergreens usually replace foliage gradually.
What is pollen for in flowering plants?|It carries the cells that lead to fertilization of the ovule.
What role do decomposers play in an ecosystem?|They break down dead material and return nutrients to the environment.
Why are fungi not classified as plants?|Fungi absorb nutrients from other material rather than photosynthesizing like most plants.
How does a whale breathe while it lives in the ocean?|It surfaces to breathe air through a blowhole connected to lungs.
Why do desert animals often come out at night?|Night is usually cooler, so they avoid daytime heat and can lose less water.
What distinguishes a vertebrate from an invertebrate?|A vertebrate has a backbone; an invertebrate does not.
How does a bird's molt differ from shedding one feather?|A molt is a recurring process of replacing some or all of the plumage.
What is one job of roots besides holding the plant in place?|Roots absorb water and dissolved minerals from the soil.
What does the word 'nocturnal' tell me about an animal's schedule?|It's generally active at night.
How does a tide pool form along a rocky shoreline?|Seawater is left behind in a hollow when the tide goes out.
What makes a lake different from a river in ordinary usage?|A lake is a basin of standing water; a river flows along a channel.
Why does wind move sand more easily than a solid slab?|Loose grains can be lifted or rolled individually, while the solid slab holds together.
What kind of rock can form when lava cools?|It forms an extrusive igneous rock.
What does a river delta usually consist of?|It's a landform made of sediment deposited where a river meets slower-moving water.
Why does fog often clear after the ground warms up?|Warming can let the air hold more water vapor, so the suspended droplets may evaporate.
How does sleet differ from snow in common American weather usage?|Sleet falls as small ice pellets, whereas snow falls as ice crystals or flakes.
What does a watershed divide separate?|It separates neighboring areas whose surface water drains toward different outlets.
Is the Antarctic continent or the Arctic Ocean at the South Pole?|The South Pole is on the Antarctic continent.
What are stalactites and which direction do they grow?|They're mineral formations that hang down from cave ceilings.
Can a river run north?|Yes. Rivers flow downhill, and downhill can be in any compass direction.
Why find a fixed landmark before giving someone directions in a park?|It gives both people a shared reference point that is easy to identify.
How does a constellation differ from a galaxy?|A constellation is a pattern or region of the sky as seen from Earth; a galaxy is a physical system of stars and other matter.
What distinguishes a solar eclipse from a lunar eclipse?|A solar eclipse occurs when the Moon blocks sunlight from part of Earth; a lunar eclipse happens when Earth's shadow falls on the Moon.
Does the Sun rise in exactly the same place on the horizon all year?|No. Its rising point shifts through the year as the Sun's apparent path changes.
Why do spinning wheels sometimes look still under a flashing light?|Each flash may catch the wheel at nearly the same angle, hiding its motion between flashes.
What is a force that can act even when two objects never touch?|Gravity can attract objects that are separated by empty space.
Why can we float in water more easily with air in our lungs?|The added air increases our volume much more than our mass, lowering average density.
Why can a freezer make existing ice crystals larger on exposed food?|Water vapor can move and redeposit, so small crystals can shrink while others grow.
What does the decimal point do in a price?|It separates whole units of currency from the fractional part.
I forgot whether twelve months and one year are different durations. Are they?|In ordinary calendar counting they describe the same duration.
Is a square always a rectangle?|Yes. A square has four right angles, which makes it a rectangle with equal sides.
What is the difference between the diameter and the radius of a circle?|A radius goes from the center to the edge; a diameter crosses the center from edge to edge.
Why do opposite faces on a rectangular box have matching areas?|Each opposite pair has the same two edge lengths.
How can I recognize a line of symmetry in a cut-out shape?|If you fold along that line, the two halves should line up.
Can I add a list of lengths if some are feet and some are inches?|Yes, but convert all of them to the same unit before adding the numbers.
How do I tell whether a whole number is divisible by three without dividing it?|Add its digits. If the sum is divisible by three, the original number is too.
What does a negative slope mean when reading left to right?|The graph goes down as the horizontal coordinate increases.
What is a permutation, in plain language?|It's an arrangement where the order of the items matters.
How is a counterexample useful in an argument?|One example that contradicts an 'always' claim is enough to show that the claim isn't universally true.
What does 'at most four' mean if I have to follow a limit?|Four is allowed, and any smaller number is allowed as well.
Should I infer that a second coin toss must be tails after getting heads?|No. If the tosses are independent, the first result doesn't change the next toss's odds.
What is the range of three scores if the lowest is six and the highest is fourteen?|The range is eight, the difference between fourteen and six.
What kind of graph would show a distribution of grouped exam scores?|A histogram can show the count of scores in each numerical interval.
Why can a survey result be misleading even with many answers?|A large group can still be unrepresentative if the same types of people were left out.
How does a dictionary usually differ from a thesaurus?|A dictionary gives meanings and usage; a thesaurus groups words with similar meanings.
How would you make a direction like 'meet by the bank' less ambiguous?|Name the place, such as 'meet outside the bank on Pine Street' or 'meet at the riverbank near the footbridge.'
How should I record a word I only partly heard in an exact transcript?|Mark it as unclear rather than quietly replacing it with a guess.
What is a good opening if I want to get straight to my request by email?|Lead with the action you want, for example, 'Could you review the two-page draft by Friday?'
How can I ask for feedback that is less vague than 'any thoughts'?|Name a specific question, such as, 'Where did the instructions become hard to follow?'
How can I keep two people from accidentally editing different copies of the same checklist?|Agree on one shared master copy and link to it instead of sending separate attachments.
What does it mean to put an event on the calendar as tentative?|It marks the time as a possibility, not a confirmed commitment.
What should I do first if a large task keeps feeling impossible to start?|Pick one small visible action, such as writing the first heading or laying out the materials.
What does it mean to reserve a little slack in a schedule?|Leave some time unallocated so a small delay doesn't disrupt the whole plan.
Why write the month as a word in an invitation sent abroad?|It avoids ambiguity between date formats that put the month or the day first.
What does a leading question do?|It signals the answer that the asker expects or prefers.
What is a workable way to mark changed places on a revised instruction sheet?|Add a short change summary and label the revised sections where readers will see them.
How could I keep track of a promise I made during a conversation?|Write down what you agreed to do and when, then use a reminder if it's easy to forget.
"""

# Each record is one semantic group. Related questions never span splits.
_EVERYDAY = """
I'm reading a recipe and there's a small letter t after a number. What could it stand for?|It can mean teaspoon, but check the recipe's key because the abbreviation isn't universal.
The band wants to practice without the brass drowning out the singer. Where should they start?|Have the singer and brass try a passage together at a lower volume, then add the other players while listening for balance.
I want to check the grain direction on a piece of wood. What should I look for?|Follow the long lines in the surface; looking at more than one face helps when the grain curves.
Why do some screw heads have a slot, while others have a cross shape?|The shapes fit different driver tips; using a matching bit helps it seat securely rather than slipping.
What's the difference between masking and painter's tape for decorating?|Painter's tape is formulated for cleaner removal from suitable painted surfaces; general masking tape may leave residue or lift paint.
My scissors push the paper forward rather than making a clean cut. What can I check?|Look for loose blades or a worn cutting edge, and try gently tightening the pivot if it's adjustable.
Why do book covers sometimes curl in a damp room?|The paper fibers absorb moisture and expand unevenly, which can bend the cover.
How should I check a luggage tag before a trip without putting my home address on display?|Check that the tag closes securely and that a reachable contact method, like an email address, is under its privacy flap.
My friend's message is just 'sure.' Can I tell if they're annoyed?|Not from that word alone. If it matters, ask a neutral follow-up rather than assuming their tone.
What is a quick way to ask someone whether they would rather walk or take the bus?|Ask, 'Would you rather walk there, or should we take the bus?'
How do I tell a group I can't finish my part of a joint project on time?|Tell them early, name the part that's delayed, and give a realistic new time or ask to redistribute the work.
What's a good way to prevent background noise during my turn on a video call?|Move away from the noise if you can, use a microphone close to you, and keep it muted while others speak.
Two people are speaking over each other in a meeting. How can I help without picking a side?|Suggest hearing each person in turn, starting with whoever was cut off.
A store clerk says the shelf label is old. How can I ask what the current price is politely?|Try, 'Could you check the current price for me before I decide?'
How do I tell a friend I want advice and not just a chance to vent?|Try, 'I'd appreciate your advice on what you would do next.'
How should I get back on topic if I interrupted my own explanation?|Say, 'Back to the main point,' then restate the key idea in one sentence.
What could I put in a lost-and-found note about a scarf without making a false claim easy?|Give the general location and date, then ask anyone claiming it to describe its color or pattern.
What can I say to thank someone for telling me I had spinach in my teeth?|Try, 'Thanks for letting me know quietly; I appreciate it.'
Can you shorten 'due to the fact that the lift is broken' for a sign?|Write 'because the lift is broken.'
What's one alternative to 'as per our conversation' in a follow-up note?|Try 'as we discussed' or, more specifically, 'following our call this morning.'
I wrote 'let's meet next Friday' on Thursday. What could make it clearer?|Replace 'next Friday' with the full date and include a time if you've agreed on one.
My draft says 'the data proves.' What if the evidence is limited?|Try 'the data suggests' and explain what remains uncertain.
How does a glossary help a beginner reading a manual?|It gives quick definitions for the manual's specialized terms in one place.
What's the difference between paraphrasing and quoting?|Paraphrasing restates an idea in new wording; quoting reproduces exact words.
How would I break up a long paragraph that's doing two jobs?|Start a new paragraph at the point where the topic or purpose changes.
How can I describe an impact in a story without using the word 'bang'?|Describe the effect: 'The door struck the wall, and the picture frame jumped.'
What does 'the ball is in your court' mean outside sports?|It means it's your turn to decide or act.
What part of speech is 'quietly' in 'She quietly opened the lid'?|'Quietly' is an adverb describing how she opened the lid.
What does it mean for a word to have a positive connotation?|It means the word suggests a favorable association beyond its literal definition.
Why might a writer use an em dash instead of a pair of parentheses?|A dash can set off an interruption more strongly, while parentheses usually make it read like an aside.
How could I ask whether a museum exhibit is open without assuming it is?|Ask, 'Is the exhibit open to visitors today?'
Can you give me a line for a library sign asking people not to move the chairs?|Try, 'Please leave the chairs where they are so the aisles stay clear.'
I have one recipe with a title but no notes. What details should I record when I try it?|Note the ingredients and amounts you actually used, the cooking conditions, and what you'd change next time.
How do I keep opened crackers crisp for a few days?|Seal them in an airtight container and store it somewhere dry.
What makes dried pasta better for storage than fresh pasta?|Drying removes much of the moisture that would otherwise make spoilage easier.
How does cracking an egg into a small bowl first help with baking?|You can remove bits of shell or spot a spoiled egg before it goes into the batter.
Why do foods brown more quickly in a shallow pan without a lid?|The open surface lets moisture escape, leaving the food's surface drier for browning.
What distinguishes a stockpot from a skillet?|A stockpot is deep with tall sides for a large volume of liquid; a skillet is shallow and wide for cooking on an exposed surface.
Why might a soup recipe tell me to sweat vegetables before adding broth?|Gentle cooking softens the vegetables and develops their flavors without much browning.
Can I use stale bread without serving it as soft sandwich bread?|Yes. Turn it into toast, croutons, or breadcrumbs if it's dry or stale but not moldy.
What gets trapped in egg whites when you whip them for a batter?|Air. Whisking catches it in many small bubbles held by egg-white proteins.
What do people mean when they call a plain cracker a palate cleanser?|Its mild taste helps remove lingering flavors before the next sample.
I have three drawers and always forget where I put tape. What simple organizational change could help?|Pick one drawer for supplies like tape, label it, and return the tape to that same drawer each time.
Should I erase an entry from a paper log when correcting an important reading?|Usually it's clearer to cross it out once so the original is readable, then write the correction beside it.
Why put the heaviest books toward the bottom of a freestanding bookcase?|It lowers the center of mass, making the bookcase less prone to tip. It doesn't replace anchoring it where required.
My picture frames look crooked even though each one is level. What's worth measuring?|Check whether the gaps and the edges you meant to align are consistent across the group.
What's a simple way to see whether a folded envelope will fit before mailing it?|Measure the widest and tallest points and compare them with the space it needs to go through or into.
How should I preview a document that will be read in black and white?|Check a grayscale preview or print a test sheet. If categories blend together, label them directly or use distinct patterns.
What is a benefit of showing a task's done condition in a checklist?|People can tell when to stop and verify the same result instead of guessing what 'complete' means.
Why write meeting decisions separately from meeting discussion?|It makes the agreed outcomes and next actions easier to find later.
What is a practical way to make a handoff note useful to a new volunteer?|Say what is finished, what is still open, and where to find the needed materials.
I don't know whether to greet an audience with good morning at a remote event. What's a neutral option?|Try 'Hello, everyone' so the greeting works in any time zone.
What can I do when a scanned page is upside down but the original is already filed away?|Rotate the scan in your document viewer or image editor, and save an oriented copy if needed.
What does a two-sided or duplex printing option change?|It prints on both sides of the paper instead of using a separate sheet for each page.
Why would a librarian put a small label with numbers and letters near the base of a book's spine?|The label gives the call number, which helps people find where the book belongs on the shelf.
I need to find one line in a long web page. What feature is faster than scrolling through it?|Use the browser's Find in Page feature and enter a distinctive word from the line.
Why can the same photo look brighter on a phone than on a laptop?|The screens can have different brightness, display settings, or viewing conditions.
When would I export an image with a transparent background?|Use transparency when you want the page or design underneath to show around the subject.
What causes a scanned copy of printed text to behave like a picture?|The scan captured pixels. It needs optical character recognition to make the text searchable or selectable.
Can I zoom into a tiny photo indefinitely to reveal more and more detail?|No. Once you exceed the detail captured in the image, zooming can only enlarge or interpolate the existing pixels.
What does a thumbnail help me do when looking through a long gallery?|It gives a small preview so you can identify likely images without opening every file.
Why does an indoor recording sometimes pick up a hollow sound?|Reflections from hard walls, floors, or ceilings add delayed copies of the direct sound.
Should I adjust an audio recording that's mostly on the left if I just want to hear it in one earbud?|Try the mono audio setting; it can mix the left and right channels into the same signal.
Why label two otherwise identical sound clips with different descriptive names?|The names tell an editor which recording is which without having to play both every time.
What is an interlude in a performance or recording?|It's a short intervening section, often between longer pieces or scenes.
How is the tone of a poem different from its meter?|Tone is the attitude or feeling conveyed by the words; meter is a recurring pattern of stresses or syllables.
What makes an eyewitness account a primary source for an event?|It comes directly from someone who observed the event, even if their memory or view was limited.
How can two biographies disagree without either author inventing details?|The authors may weigh the same evidence differently or draw on sources with different perspectives.
What is the difference between an archive and an exhibition?|An archive preserves records for later use; an exhibition selects and presents items for viewing.
What would the scale on a floor plan let me work out?|It relates a distance on the drawing to the corresponding real-world distance.
Why should a diagram's arrows have clear starting and ending points?|Clear endpoints show which objects are connected and the direction of the relationship.
What does a cutaway illustration show that a silhouette does not?|It exposes interior parts as if a section of the exterior had been removed.
Why are stairs easier to climb when their risers are all the same height?|Your stride can stay consistent; an unexpectedly high or low step can disrupt it.
I need a surface that won't reflect the projector sharply. Is matte or glossy a better choice?|A matte surface scatters light rather than creating a strong specular reflection.
In a line drawing, how can I suggest that one object is in front of another?|Let the front object's outline interrupt the outline of the object behind it.
What is a panorama in photography?|It's a wide view, sometimes made by stitching together several overlapping images.
Why do footpaths often zigzag up very steep hills?|A longer zigzag route can reduce the slope along the path compared with walking straight uphill.
What might leave parallel scratch marks on rock in a glaciated valley?|Grit and stones frozen into moving ice can scrape lines into the bedrock.
How does a rough surface help a candle burn steadier in a draft if I place it behind a screen?|The screen matters, not surface roughness: it can block air currents that would otherwise disturb the flame.
When can a shadow taken at noon help estimate an object's height?|If you know the Sun's elevation or compare it with a known-height object casting a shadow on the same level ground.
How does an hourglass keep time after you turn it over?|A roughly steady flow of sand through the narrow opening marks a fixed interval.
Why do shiny and matte patches on the same page sometimes look different shades to me?|Their surfaces reflect light differently. A glossy patch can send a bright reflected highlight toward your eye.
By how much does the outside path around a standard track differ from an inside path?|It depends on lane widths and geometry. The outside lane travels farther around the bends unless its start is staggered.
How does a free-throw line help players in basketball practice?|It gives them a repeatable position from which to practice the same shot.
In chess, can a knight move over pieces that sit between its start and destination?|Yes. A knight can jump over intervening pieces, though its destination still has to be legal.
How do I check whether the tiles in a square mosaic are laid out evenly?|Sight along the rows or use a straightedge and look for uneven joints and drifting lines.
For a fair taste test with two similar snacks, why hide the package?|Brand labels can influence what people expect to taste, even when the samples are similar.
What question checks whether a battery is the issue when a small clock stops?|Does the clock start again with a correctly installed fresh battery of the right type?
Can a paper airplane have a lower speed and travel farther than another one?|Yes. Glide efficiency and how long it stays aloft also affect how far it travels.
Why do rolling pins often have handles that don't turn with the cylinder?|Separate handles let your hands stay steady while the roller spins across the dough.
What makes a thermometer with a tiny marked scale difficult to read from an angle?|Parallax can shift the apparent position of the reading against the scale.
I can hear the first word of a recording but not where it ends. How can I mark it reliably?|Listen to a short section at reduced speed and use the waveform as a guide, then mark uncertainty if the voices run together.
How would I announce that a small event has no reserved seating?|Say, 'Seats aren't assigned. Please choose any available seat when you arrive.'
One event starts as soon as another ends. Is there any buffer in the schedule?|No. A late finish at the first event would directly cut into the next one.
Can I compare two shifts if one is paid per hour and the other is paid for the whole shift?|Yes. Use the shift length to convert them to the same basis before comparing.
If a coin slips under a rug, is the rug on top of the coin or is the coin on top of the rug?|The rug is on top of the coin.
My desk lamp is off but my room isn't dark. Does that show the lamp is broken?|No. Other light sources can keep the room lit; you haven't tested whether the lamp can turn on.
Which clue distinguishes writing with a reusable stencil from freehand lettering?|Repeated letters with the same shape and gaps for stencil bridges point toward a stencil.
What is the difference between highlighting a sentence and writing a margin note about it?|Highlighting points it out. A margin note can record why it matters or what question it raises.
Why label a graph's axes if its title is already descriptive?|Axis labels say what each position measures and in what units, which the title may not specify.
Why read a museum caption before trying to date an unfamiliar object by its appearance?|The caption can supply documented context; older-looking styles and materials may also have been used later.
"""

_PLACES = """
Japan|Tokyo|Asia|Japanese|Mount Fuji
France|Paris|Europe|French|the Eiffel Tower
Portugal|Lisbon|Europe|Portuguese|the Belém Tower
Spain|Madrid|Europe|Spanish|the Alhambra
Italy|Rome|Europe|Italian|the Colosseum
Greece|Athens|Europe|Greek|the Parthenon
Germany|Berlin|Europe|German|the Brandenburg Gate
Poland|Warsaw|Europe|Polish|Wawel Castle
Hungary|Budapest|Europe|Hungarian|Lake Balaton
Austria|Vienna|Europe|German|Schönbrunn Palace
Slovakia|Bratislava|Europe|Slovak|the High Tatras
Czechia|Prague|Europe|Czech|the Charles Bridge
Slovenia|Ljubljana|Europe|Slovene|Lake Bled
Croatia|Zagreb|Europe|Croatian|the city walls of Dubrovnik
Estonia|Tallinn|Europe|Estonian|the old town of Tallinn
Latvia|Riga|Europe|Latvian|the Gauja River
Lithuania|Vilnius|Europe|Lithuanian|Trakai Island Castle
Sweden|Stockholm|Europe|Swedish|the island of Gotland
Norway|Oslo|Europe|Norwegian|Geirangerfjord
Denmark|Copenhagen|Europe|Danish|Kronborg Castle
Iceland|Reykjavik|Europe|Icelandic|the geysers of Haukadalur
Finland|Helsinki|Europe|Finnish|the fortress of Suomenlinna
Ireland|Dublin|Europe|Irish|the Cliffs of Moher
Belgium|Brussels|Europe|Dutch|the medieval center of Bruges
Netherlands|Amsterdam|Europe|Dutch|the windmills at Kinderdijk
Switzerland|Bern|Europe|Romansh|the Jungfrau
Romania|Bucharest|Europe|Romanian|the Danube Delta
Bulgaria|Sofia|Europe|Bulgarian|Rila Monastery
Albania|Tirana|Europe|Albanian|the ruins at Butrint
Montenegro|Podgorica|Europe|Montenegrin|the Bay of Kotor
Serbia|Belgrade|Europe|Serbian|the Kalemegdan fortress
North Macedonia|Skopje|Europe|Macedonian|the ancient theater at Ohrid
Ukraine|Kyiv|Europe|Ukrainian|the Carpathian Mountains near Hoverla
Moldova|Chișinău|Europe|Romanian|the Orheiul Vechi archaeological site
Georgia|Tbilisi|the Caucasus|Georgian|the cave city of Vardzia
Armenia|Yerevan|the Caucasus|Armenian|the monastery of Geghard
Azerbaijan|Baku|the Caucasus|Azerbaijani|the rock carvings at Gobustan
Uzbekistan|Tashkent|Central Asia|Uzbek|the Registan in Samarkand
Kyrgyzstan|Bishkek|Central Asia|Kyrgyz|Lake Issyk-Kul
Tajikistan|Dushanbe|Central Asia|Tajik|the Pamir Mountains near Ismoil Somoni Peak
Mongolia|Ulaanbaatar|Asia|Mongolian|the Flaming Cliffs in the Gobi
China|Beijing|Asia|Mandarin Chinese|the Temple of Heaven
South Korea|Seoul|Asia|Korean|the volcanic island of Jeju
Vietnam|Hanoi|Southeast Asia|Vietnamese|Ha Long Bay
Thailand|Bangkok|Southeast Asia|Thai|the ruins of Ayutthaya
Cambodia|Phnom Penh|Southeast Asia|Khmer|Angkor Wat
Laos|Vientiane|Southeast Asia|Lao|the Plain of Jars
Malaysia|Kuala Lumpur|Southeast Asia|Malay|the Petronas Twin Towers
Philippines|Manila|Southeast Asia|Filipino|the Chocolate Hills of Bohol
Brunei|Bandar Seri Begawan|Southeast Asia|Malay|the Omar Ali Saifuddien Mosque
Nepal|Kathmandu|South Asia|Nepali|the city square at Bhaktapur
Bhutan|Thimphu|South Asia|Dzongkha|the Tiger's Nest monastery
Bangladesh|Dhaka|South Asia|Bangla|the mosque city of Bagerhat
Pakistan|Islamabad|South Asia|Urdu|the ruins of Mohenjo-daro
India|New Delhi|South Asia|Hindi|the Taj Mahal
Maldives|Malé|South Asia|Dhivehi|the coral atolls around Ari
Iran|Tehran|Asia|Persian|the ruins of Persepolis
Iraq|Baghdad|Asia|Arabic|the ancient city of Ur
Jordan|Amman|Asia|Arabic|the rock-cut city of Petra
Oman|Muscat|Asia|Arabic|Bahla Fort
Qatar|Doha|Asia|Arabic|Al Zubarah Fort
United Arab Emirates|Abu Dhabi|Asia|Arabic|the Burj Khalifa
Saudi Arabia|Riyadh|Asia|Arabic|the rock-cut tombs at Hegra
Egypt|Cairo|Africa|Arabic|the Great Sphinx of Giza
Morocco|Rabat|Africa|Arabic|the old medina of Fez
Algeria|Algiers|Africa|Arabic|the Roman ruins at Timgad
Tunisia|Tunis|Africa|Arabic|the amphitheater at El Jem
Senegal|Dakar|Africa|French|the island of Gorée
Ghana|Accra|Africa|English|Cape Coast Castle
Nigeria|Abuja|Africa|English|Zuma Rock
Kenya|Nairobi|Africa|Swahili|Mount Kenya
Uganda|Kampala|Africa|English|the Kasubi Tombs
Rwanda|Kigali|Africa|Kinyarwanda|Volcanoes National Park in the Virunga range
Ethiopia|Addis Ababa|Africa|Amharic|the rock-hewn churches of Lalibela
Tanzania|Dodoma|Africa|Swahili|Mount Kilimanjaro
Zambia|Lusaka|Africa|English|South Luangwa National Park
Zimbabwe|Harare|Africa|Shona|the stone ruins of Great Zimbabwe
Botswana|Gaborone|Africa|English|the Okavango Delta
Namibia|Windhoek|Africa|English|the dunes of Sossusvlei
Mozambique|Maputo|Africa|Portuguese|the Island of Mozambique
Madagascar|Antananarivo|Africa|Malagasy|the Avenue of the Baobabs
Mauritius|Port Louis|Africa|Mauritian Creole|Le Morne Brabant
Seychelles|Victoria|Africa|Seychellois Creole|the Vallée de Mai
Australia|Canberra|Oceania|English|Uluru
New Zealand|Wellington|Oceania|Māori|the geothermal area at Rotorua
Fiji|Suva|Oceania|Fijian|the town of Levuka
Samoa|Apia|Oceania|Samoan|the Sale'aula lava fields
Tonga|Nukuʻalofa|Oceania|Tongan|the Ha'amonga ʻa Maui trilithon
Papua New Guinea|Port Moresby|Oceania|Tok Pisin|the Kokoda Track
Vanuatu|Port Vila|Oceania|Bislama|Mount Yasur
Canada|Ottawa|North America|French|the Bay of Fundy
United States|Washington, D.C.|North America|English|the Grand Canyon
Mexico|Mexico City|North America|Spanish|the pyramids at Teotihuacan
Guatemala|Guatemala City|Central America|Spanish|the Mayan ruins at Tikal
Belize|Belmopan|Central America|English|the Great Blue Hole
Honduras|Tegucigalpa|Central America|Spanish|the Maya ruins at Copán
El Salvador|San Salvador|Central America|Spanish|the archaeological site at Joya de Cerén
Nicaragua|Managua|Central America|Spanish|the island of Ometepe
Costa Rica|San José|Central America|Spanish|Arenal Volcano
Panama|Panama City|Central America|Spanish|the Gatun Locks
Cuba|Havana|the Caribbean|Spanish|the Viñales Valley
Haiti|Port-au-Prince|the Caribbean|Haitian Creole|Citadelle Laferrière
Dominican Republic|Santo Domingo|the Caribbean|Spanish|the Colonial City of Santo Domingo
Jamaica|Kingston|the Caribbean|English|Dunn's River Falls
Bahamas|Nassau|the Caribbean|English|the pink beaches of Harbour Island
Barbados|Bridgetown|the Caribbean|English|Harrison's Cave
Trinidad and Tobago|Port of Spain|the Caribbean|English|Pitch Lake
Colombia|Bogotá|South America|Spanish|the walled city of Cartagena
Venezuela|Caracas|South America|Spanish|Angel Falls
Guyana|Georgetown|South America|English|Kaieteur Falls
Suriname|Paramaribo|South America|Dutch|the Central Suriname Nature Reserve
Ecuador|Quito|South America|Spanish|the Galápagos Islands
Peru|Lima|South America|Spanish|Machu Picchu
Brazil|Brasília|South America|Portuguese|the Christ the Redeemer statue
Chile|Santiago|South America|Spanish|the Atacama Desert
Argentina|Buenos Aires|South America|Spanish|the Perito Moreno Glacier
Uruguay|Montevideo|South America|Spanish|the historic quarter of Colonia del Sacramento
Paraguay|Asunción|South America|Guaraní|the Jesuit ruins of Trinidad
"""

_ELEMENTS = """
Hydrogen H Helium He Lithium Li Beryllium Be Boron B Carbon C Nitrogen N Oxygen O Fluorine F Neon Ne
Sodium Na Magnesium Mg Aluminum Al Silicon Si Phosphorus P Sulfur S Chlorine Cl Argon Ar Potassium K Calcium Ca
Scandium Sc Titanium Ti Vanadium V Chromium Cr Manganese Mn Iron Fe Cobalt Co Nickel Ni Copper Cu Zinc Zn
Gallium Ga Germanium Ge Arsenic As Selenium Se Bromine Br Krypton Kr Rubidium Rb Strontium Sr Yttrium Y Zirconium Zr
Niobium Nb Molybdenum Mo Technetium Tc Ruthenium Ru Rhodium Rh Palladium Pd Silver Ag Cadmium Cd Indium In Tin Sn
Antimony Sb Tellurium Te Iodine I Xenon Xe Cesium Cs Barium Ba Lanthanum La Cerium Ce Praseodymium Pr Neodymium Nd
Promethium Pm Samarium Sm Europium Eu Gadolinium Gd Terbium Tb Dysprosium Dy Holmium Ho Erbium Er Thulium Tm Ytterbium Yb
Lutetium Lu Hafnium Hf Tantalum Ta Tungsten W Rhenium Re Osmium Os Iridium Ir Platinum Pt Gold Au Mercury Hg
Thallium Tl Lead Pb Bismuth Bi Polonium Po Astatine At Radon Rn Francium Fr Radium Ra Actinium Ac Thorium Th
Protactinium Pa Uranium U Neptunium Np Plutonium Pu Americium Am Curium Cm Berkelium Bk Californium Cf Einsteinium Es Fermium Fm
Mendelevium Md Nobelium No Lawrencium Lr Rutherfordium Rf Dubnium Db Seaborgium Sg Bohrium Bh Hassium Hs Meitnerium Mt Darmstadtium Ds
Roentgenium Rg Copernicium Cn Nihonium Nh Flerovium Fl Moscovium Mc Livermorium Lv Tennessine Ts Oganesson Og
"""


_KNOWLEDGE = """
ASTRONOMY
Mercury|the planet nearest the Sun|It circles the Sun faster than any other planet.
Venus|the planet with the highest average surface temperature|Its dense carbon dioxide atmosphere traps heat effectively.
Mars|the home of Olympus Mons|Iron-rich dust gives much of the surface a reddish tint.
Jupiter|the planet with the most mass|Its Great Red Spot is a long-lived storm.
Saturn|the planet most famous for its bright rings|Much of its ring material is water ice.
Uranus|the first planet discovered with a telescope|It rotates with its axis tipped far onto its side.
Neptune|the planet farthest from the Sun|It was predicted from its gravitational effects before it was observed and identified.
Pluto|the dwarf planet with a bright heart-shaped region|It and its largest moon, Charon, always turn the same faces toward one another.
Europa|Jupiter's moon thought to have an ocean beneath its icy crust|Its surface is crossed by many long dark lines.
Titan|Saturn's largest moon|It has lakes and seas of liquid methane and ethane.
Ganymede|the largest moon in the solar system|It is larger in diameter than the planet Mercury.
Io|the Jovian moon famous for active sulfurous volcanoes|Gravitational tides supply its intense internal heating.
Enceladus|the small Saturnian moon that sprays icy material from its south polar region|Material escaping from it supplies Saturn's faint E ring.
Triton|Neptune's largest moon|It goes around Neptune opposite the direction of the planet's rotation.
Ceres|the only dwarf planet in the main asteroid belt|Some of its bright patches are salt deposits.
Vesta|the main-belt asteroid with a vast crater called Rheasilvia|It is the parent body of a group of rocky meteorites found on Earth.
Phobos|the larger of Mars's two moons|It orbits Mars closer than Deimos does.
Callisto|the outermost of Jupiter's four Galilean moons|Its ancient surface is heavily cratered.
ROCKS AND MINERALS
Basalt|the dark fine-grained rock that makes up much of the ocean floor|It forms when lava cools at or near the surface.
Granite|the coarse igneous rock often made of quartz, feldspar, and mica|It generally cools slowly enough for its crystals to grow visibly.
Obsidian|the natural glass that forms from rapidly cooled lava|Its fracture surfaces can be smooth and curved, with very sharp edges.
Pumice|volcanic rock filled with gas-bubble holes, some of which can float|Its many open spaces make it useful as a lightweight abrasive.
Limestone|the sedimentary rock made mainly of calcium carbonate|Dissolution of this rock can produce caves and sinkholes.
Sandstone|sedimentary rock made chiefly from grains the size of sand|Its grains can preserve ripples from moving water or wind.
Shale|fine sedimentary rock that readily splits into thin layers|It is largely made of compacted clay and silt particles.
Conglomerate|sedimentary rock with conspicuously rounded pebbles in it|The rounded grains suggest abrasion during transport before burial.
Breccia|rock with conspicuously angular fragments held together|Sharp fragments can suggest that the pieces were not transported far, though they have several possible origins.
Marble|the metamorphic rock formed by recrystallizing limestone or dolostone|Its interlocking crystals can take a smooth polish.
Slate|a metamorphic rock often split into flat roofing tiles|It can form from shale under relatively mild metamorphic conditions.
Schist|a metamorphic rock with easily visible flakes aligned in layers|Mica often gives it a glittering appearance.
Gneiss|a metamorphic rock known for bands of light and dark minerals|Its bands may form when minerals separate or are rearranged under high heat and pressure.
Quartzite|the metamorphic rock formed from quartz-rich sandstone|Its fused grains make it hard and often resistant to weathering.
Halite|the mineral commonly called rock salt|It typically breaks into pieces with nearly cubic cleavage surfaces.
Gypsum|the soft mineral widely used in plaster and drywall|It contains water within its crystal structure.
Magnetite|the common iron oxide that a simple magnet readily attracts|Naturally magnetized specimens of it are called lodestones.
Pyrite|the brassy mineral often called fool's gold|It can form striking cubic crystals, unlike the usual forms of native gold.
Talc|the softest mineral on the Mohs scale|It often feels smooth or soapy to the touch.
Corundum|the mineral whose red gem variety is ruby|Other gem varieties of this mineral are sapphires.
ANIMALS
Octopus|an eight-armed mollusk that can squeeze through narrow crevices|It can quickly change its skin pattern using specialized pigment cells.
Narwhal|the Arctic whale with a long spiral tusk|The tusk is an elongated tooth, most commonly seen in males.
Platypus|the egg-laying Australian mammal with a ducklike bill|Its bill can sense faint electric signals from prey.
Echidna|a spiny egg-laying mammal that eats insects|It uses a long sticky tongue to collect its food.
Beaver|the rodent that commonly builds dams from branches|Its activity can turn a small stream into wetland habitat.
Aardvark|a long-snouted African mammal that digs into termite mounds|Its strong claws also let it dig large burrows.
Pangolin|a mammal covered in overlapping scales made of keratin|It can roll into a ball to protect its softer underside.
Sea otter|a marine mammal known for opening shellfish with a stone|Its dense fur provides insulation instead of a thick blubber layer.
Bowerbird|a bird famous for building and decorating a courtship structure|The decorated bower is a display site, not the nest where eggs are laid.
Flamingo|the long-legged wading bird often pink from pigments in its diet|It filters small food particles with its specialized bill.
Kakapo|the flightless nocturnal parrot native to New Zealand|It climbs well despite being unable to fly.
Kiwi|a flightless New Zealand bird with nostrils near the tip of its bill|It can use smell to locate food while probing the ground.
Cassowary|a large flightless bird with a helmetlike casque|It helps disperse seeds by eating and passing rainforest fruits.
Emperor penguin|the Antarctic penguin whose male incubates the egg through winter|The egg rests on the parent's feet under a fold of skin.
Archerfish|the fish that can knock insects down with a jet of water|It compensates for the apparent shift in the target caused by light bending at the water surface.
Mudskipper|a fish that regularly moves over mud on land|Its pectoral fins help it push and pull its body over the ground.
Seahorse|the fish whose male carries developing offspring in a brood pouch|It uses a grasping tail to hold onto vegetation or other supports.
Clownfish|the small reef fish that often shelters among sea anemone tentacles|Mucus on its skin helps protect it from the anemone's stings.
Axolotl|the Mexican salamander famous for retaining feathery external gills as an adult|It can regrow lost limbs.
Horseshoe crab|the marine arthropod with a curved shield and a long pointed tail|It is more closely related to spiders than to true crabs.
Monarch butterfly|the orange-and-black butterfly known for long migrations across parts of North America|Its caterpillars feed on milkweed.
Dragonfly|a flying insect whose young commonly hunt underwater|The adults can maneuver and hunt other insects while in flight.
Honeybee|an insect that uses a waggle dance to communicate food locations|The dance can convey a direction relative to the Sun and an approximate distance.
Leafcutter ant|an ant that gathers plant pieces to cultivate fungi|The harvested leaves are used to feed the fungal garden rather than mainly as direct food for the ants.
Termite|an insect that often lives in a colony and can digest wood with help from gut microbes|Despite social similarities to ants, it belongs to the cockroach lineage.
Sea star|a marine invertebrate that commonly has five arms and tube feet|Many species can push part of the stomach outside the body to digest prey.
Sea cucumber|the elongated echinoderm with a soft leathery body|Many species process seafloor sediment to collect food.
Nautilus|the chambered-shell relative of squids and octopuses|Changing the amount of liquid in shell chambers helps control buoyancy.
Chameleon|a lizard whose eyes can look in different directions independently|It can shoot a long sticky tongue at prey.
Gecko|a lizard famous for climbing smooth surfaces with specialized toe pads|Tiny hairs on the pads generate adhesion by close contact with the surface.
WORD USE
Ephemeral|lasting for a very short time|The mayfly's appearance was ephemeral; by sunset it was gone.
Frugal|careful about spending or wasting resources|A frugal cook saves vegetable scraps for stock.
Lucid|clear and easy to understand|The guide gave a lucid account of a confusing route.
Tentative|not definite or fully settled|Our tentative date can change after we check the room schedule.
Candid|honest and direct, especially about something awkward|Her candid review acknowledged that half the examples needed rewriting.
Amiable|friendly and pleasant|The amiable host welcomed the unexpected visitors.
Arduous|requiring a great deal of effort|Hauling the boxes up five flights was arduous.
Resilient|able to recover after difficulty|The resilient meadow plants began growing again after the flood.
Tedious|boring because it is lengthy or repetitive|Checking hundreds of identical labels was tedious.
Obsolete|no longer in use because something has replaced it|The instruction booklet still referred to obsolete equipment.
Pivotal|crucial to how something turns out|The decision to switch venues was pivotal to the festival's success.
Futile|unlikely to achieve the desired result because it cannot work|It was futile to look for a key after learning the lock took a code.
Pragmatic|focused on what works in practice|Borrowing a cart for the move was a pragmatic choice.
Nuance|a subtle difference in meaning, tone, or expression|A small pause added a nuance that made her agreement sound less certain.
Alleviate|to make a problem or burden less severe|A second checkout line could alleviate the long wait.
Rectify|to correct an error or put something right|The editor promised to rectify the misspelled names.
Dwindle|to become gradually smaller or fewer|Our stack of blank postcards began to dwindle.
Scrutinize|to examine something very closely|We had to scrutinize each ticket to find the faded date.
Concur|to agree with someone or something|The chair and the treasurer concur on postponing the purchase.
Dissent|to disagree with an official or prevailing opinion|One reviewer chose to dissent from the panel's recommendation.
Reiterate|to state something again, usually for emphasis|Let me reiterate that all the bags have to fit under that shelf.
Circumvent|to find a way around an obstacle or rule|The hikers circumvented the muddy section by taking a side path.
Consolidate|to bring several things together into one whole|We can consolidate the separate supply lists into one page.
Mitigate|to make an effect less harmful or severe|Planting a windbreak can mitigate damage to the young trees.
Envision|to picture something mentally, especially in the future|She could envision the empty lot becoming a garden.
Reconcile|to bring two accounts, ideas, or people back into agreement|The clerk had to reconcile the sales records with the cash in the drawer.
Infer|to draw a conclusion from clues or evidence|From the umbrellas at the door, I infer it has been raining.
Terse|using very few words, sometimes abruptly|His terse answer was simply 'not yet.'
Vague|unclear or lacking specific details|The note was too vague to tell us which entrance to use.
Verbose|using more words than necessary|The first draft was too verbose for a small sign.
Coherent|organized so its parts make sense together|The scattered notes eventually became one coherent explanation.
Anecdote|a short story about a particular incident|She began the talk with an anecdote about her first bicycle.
Caveat|a warning or condition that limits a statement|You can borrow the ladder, with the caveat that it must be back tonight.
Nuanced|taking subtle differences or qualifying details into account|His nuanced answer separated the cost of supplies from the value of the work.
Arbitrary|based on choice or whim rather than a relevant reason|Choosing blue folders only on Tuesdays was an arbitrary rule.
Meticulous|extremely careful about small details|The meticulous repairer recorded which screw came from every hole.
Impromptu|done with little or no preparation|The guests gave an impromptu performance after the concert was canceled.
Hesitant|uncertain or slow to act because of doubt|The child was hesitant to step onto the wobbly bridge.
Ambivalent|having mixed feelings about something|I was ambivalent about moving: excited for the work and sad to leave my friends.
Vindicate|to show that someone or their claim was right or justified|The matching records helped vindicate her account of what happened.
Perennial|lasting several years or returning repeatedly|We planted perennial herbs so we wouldn't need to sow them every spring.
Incidental|minor or secondary to the main thing|The brochure treats parking information as incidental to the museum map.
Lavish|very generous or abundant, sometimes extravagant|They gave the small bakery lavish praise after trying its rye bread.
Meager|small or inadequate in amount|The travelers made dinner from their meager supply of rice.
Plausible|reasonable enough to be believed, even without proof|The explanation sounded plausible, but we still checked the records.
Cumbersome|awkward to handle because of size, weight, or complexity|The cumbersome cart caught on both sides of the doorway.
Murky|dark and cloudy, or figuratively unclear|The pond became murky after several days of heavy rain.
Sparse|thinly scattered or few in number|The trees were sparse enough that we could see the hilltop.
Sturdy|solid and not easily damaged|The sturdy crate carried the heavy books without bending.
Voracious|eager to consume a great deal|The voracious reader brought four novels on the weekend trip.
MUSIC AND ARTS
Fugue|a composition in which a theme enters successively in different voices|Each new entrance can overlap activity already underway in the other voices.
Sonata|a multi-movement work commonly written for one or a few instruments|A work by this name doesn't have to use sonata form in every movement.
Rondo|a musical form in which a main section alternates with contrasting sections|A pattern such as A B A C A illustrates the form.
Ostinato|a musical pattern repeatedly played under changing material|The repeated figure can be rhythmic, melodic, or a combination of the two.
Canon|a composition in which one part imitates another after a delay|A simple round is one familiar kind of this musical form.
Arpeggio|a chord whose notes are sounded separately in sequence|A harpist can play one by sweeping across selected strings.
Crescendo|an instruction to get gradually louder|The marking often resembles a narrow wedge opening to the right.
Diminuendo|an instruction to become gradually quieter|It describes a change over time, rather than an immediately soft dynamic.
Glissando|a glide between two musical pitches|On a trombone it can be played as a smooth slide within available positions.
Legato|an instruction to connect notes smoothly|A phrase can use this articulation even if the pitches are changing quickly.
Staccato|an instruction to play notes short and separated|A small dot above or below a note commonly marks this articulation.
Fermata|a mark that calls for holding a note or pause longer than its written value|In an ensemble the conductor may indicate when to end the held sound.
Tremolo|a rapid reiteration of a note or alternation between tones|String players can create it with fast motions of the bow.
Vibrato|a slight periodic variation in musical pitch|A singer can sustain one named note while its pitch gently fluctuates.
Ukulele|a small plucked string instrument usually fitted with four strings and associated with Hawaii|It developed from instruments brought to Hawaii by Portuguese immigrants.
Oboe|a high woodwind often picked to sound the tuning note for an orchestra|It makes sound with two cane blades vibrating against one another.
Timpani|tunable kettle drums common in an orchestra|A pedal can change the tension of many modern instruments while the player performs.
Marimba|a mallet instrument with wooden bars and resonator tubes|The resonators reinforce the pitch of the struck bars.
Celesta|a keyboard instrument with tuned metal plates that make a bell-like sound|Its keys operate hammers rather than valves or pipes.
Bassoon|a low double-reed woodwind with a folded bore|The player blows through a curved metal tube called a bocal.
Accordion|a portable bellows instrument with keys or buttons and vibrating reeds|Changing the direction of the bellows keeps air moving through the instrument.
Harmonica|a pocket-sized instrument played by blowing or drawing air through holes|Different reeds may sound on the breath in and the breath out.
Fresco|painting on a wall with pigments applied to fresh plaster|In the traditional wet method the pigment is fixed as the lime plaster sets.
Mosaic|an image assembled from many small pieces of colored material|Pieces of stone, ceramic, or glass are often set in mortar.
Collage|a piece made by attaching separate materials to a surface|It may combine paper, fabric, or other textures in one composition.
Linocut|a print made from a carved sheet of linoleum|Ink transfers from the raised areas that the artist leaves uncut.
Watercolor|painting with pigment dispersed in water, often in transparent layers|Unpainted paper can supply the lightest highlights.
Tempera|paint whose pigment is mixed with a water-miscible binder such as egg yolk|Traditional egg-based versions dry quickly and can be built up with short strokes.
Impasto|paint applied so thickly that marks stand out from the surface|The raised strokes can catch side lighting and cast tiny shadows.
Pointillism|a painting technique using many small dots of color|Viewed at a distance, neighboring dots contribute to an impression of blended color.
Triptych|an artwork made of three panels|A central panel is often flanked by two narrower ones.
Diptych|a work of art arranged in two panels|The two panels may be joined with a hinge so they can close together.
Still life|an artwork centered on a set of inanimate objects|A painter might arrange a pitcher, fruit, and fabric to study light and texture.
Self-portrait|a portrayal an artist makes of themself|The artist may work from a mirror or photograph rather than from another sitter.
"""


_CULTURE = """
Who wrote Pride and Prejudice?|Jane Austen|What sort of relationship do Elizabeth Bennet and Mr. Darcy start with?|They make unflattering first impressions on each other before revising their judgments.
Which novelist created the detective Sherlock Holmes?|Arthur Conan Doyle|Who often narrates Holmes's cases?|Doctor Watson, his friend and companion, tells many of the stories.
Who wrote The Odyssey in the traditional attribution?|Homer|Who remains on Ithaca while Odysseus struggles to return?|His wife, Penelope, waits and resists being pressured into another marriage.
Who wrote A Christmas Carol?|Charles Dickens|What does the Ghost of Christmas Yet to Come show Scrooge about his own death?|Scrooge sees that people react with relief or indifference, forcing him to imagine the consequences of his way of life.
Who wrote Frankenstein?|Mary Shelley|Is Frankenstein the name of the creature or its creator in the novel?|The name belongs to Victor Frankenstein, the scientist who creates the unnamed creature.
Who wrote The Yellow Wallpaper?|Charlotte Perkins Gilman|What does the narrator become fixated on in The Yellow Wallpaper?|She scrutinizes the strange pattern on the walls of the room where she is confined.
Who wrote Don Quixote?|Miguel de Cervantes|What does Don Quixote mistake for giants?|He charges at windmills that he imagines to be giants.
Who wrote the poem The Raven?|Edgar Allan Poe|What word does the bird repeatedly say in The Raven?|Its refrain is 'nevermore.'
Who wrote The Tale of Genji?|Murasaki Shikibu|What setting appears frequently in The Tale of Genji?|It follows life and relationships within and around the Japanese imperial court of the Heian period.
Who wrote the play Waiting for Godot?|Samuel Beckett|Does Godot arrive during the play?|No. The central characters keep waiting, but Godot does not appear onstage.
Who wrote Anne of Green Gables?|Lucy Maud Montgomery|What Canadian island is the main setting for Anne of Green Gables?|Most of the story takes place on Prince Edward Island.
Who wrote Journey to the Center of the Earth?|Jules Verne|Where do the explorers begin the descent in Journey to the Center of the Earth?|They enter through a volcano in Iceland.
Who wrote Little Women?|Louisa May Alcott|What is the last name of the sisters in Little Women?|Their family name is March.
Who wrote The Importance of Being Earnest?|Oscar Wilde|What makes the play's title a pun?|Ernest is a man's name, while earnest means sincere or serious.
Who wrote the novel Jane Eyre?|Charlotte Brontë|What work brings Jane Eyre to Thornfield Hall?|She is hired as a governess.
Who painted the Mona Lisa?|Leonardo da Vinci|What detail of the Mona Lisa is often described as enigmatic?|The sitter's slight smile can look differently expressive depending on where you focus.
Who painted The Starry Night from Saint-Rémy?|Vincent van Gogh|What dark tree shape rises on the left of The Starry Night?|A cypress stands in the foreground against the swirling sky.
Who painted the Impression, Sunrise that helped give Impressionism its name?|Claude Monet|What warm color stands out against the cool mist in Impression, Sunrise?|The orange sun contrasts with the blue-gray scene.
Who painted The Birth of Venus now in the Uffizi?|Sandro Botticelli|What is Venus standing on in Botticelli's Birth of Venus?|She stands on a large scallop shell.
Who painted Las Meninas?|Diego Velázquez|What reflects two royal figures in the background of Las Meninas?|A small mirror shows the king and queen.
Who painted Girl with a Pearl Earring?|Johannes Vermeer|Is Girl with a Pearl Earring known to be a commissioned portrait of an identified sitter?|No. It is usually understood as a study of a character type, and the sitter isn't securely identified.
Who designed the woodblock print The Great Wave off Kanagawa?|Katsushika Hokusai|Which mountain is visible far behind the wave in Hokusai's well-known print?|Mount Fuji appears low in the distance between the waves.
Who sculpted the well-known marble David unveiled in Florence in 1504?|Michelangelo|What moment does Michelangelo's David suggest, before or after the encounter with Goliath?|His pose suggests the moments before the encounter, while he is watching and preparing.
What material is the Sistine Chapel ceiling fresco painted on?|The images were painted on plaster.|Which section of that ceiling has the nearly touching hands?|It is the scene known as The Creation of Adam.
Who composed The Four Seasons for violin and strings?|Antonio Vivaldi|How many violin concertos make up Vivaldi's Four Seasons?|There are four concertos, one for each season.
Who composed the Goldberg Variations?|Johann Sebastian Bach|What kind of piece opens and returns at the end of the Goldberg Variations?|An aria frames the set of variations.
Who wrote the music for The Nutcracker ballet?|Pyotr Ilyich Tchaikovsky|What keyboard instrument gives the Dance of the Sugar Plum Fairy its distinctive sound?|The celesta supplies the sparkling bell-like sound.
Who composed the opera The Magic Flute?|Wolfgang Amadeus Mozart|What kind of character is Papageno in The Magic Flute?|He is a bird catcher who accompanies Prince Tamino.
Who composed the original music for the orchestral work The Planets?|Gustav Holst|Does Holst's original seven-movement suite include Earth?|No. The suite has no movement about Earth.
Who composed the Carnival of the Animals?|Camille Saint-Saëns|In The Swan from Carnival of the Animals, which instrument usually carries the long melody?|A solo cello plays the main melody over flowing piano accompaniment.
Who composed Peter and the Wolf?|Sergei Prokofiev|How does Peter and the Wolf make it easy to follow the different characters by ear?|It assigns characteristic instruments or musical themes to individual characters.
Who is associated with early movable metal type printing in Europe and a celebrated printed Bible?|Johannes Gutenberg|Why did movable type help with printing different pages?|Individual letters could be rearranged and reused instead of making an entirely new block for every page.
Who was the first person to walk on the Moon?|Neil Armstrong|What was the name of the lunar module that touched down with Armstrong and Aldrin?|The lunar module was called Eagle.
Which early aviator flew solo across the Atlantic from New York to Paris in 1927?|Charles Lindbergh|What was the name painted on Lindbergh's aircraft?|The airplane was named the Spirit of St. Louis.
Who was the first woman to win a Nobel Prize?|Marie Curie|In which two scientific fields did Marie Curie receive Nobel Prizes?|She shared a prize in physics and later received one in chemistry.
Who was the first person to travel into outer space?|Yuri Gagarin|What was the name of the spacecraft used on Gagarin's famous flight?|He flew aboard Vostok 1.
Who was the first woman to travel into space?|Valentina Tereshkova|What was the name of Tereshkova's spacecraft in 1963?|Her spacecraft was Vostok 6.
Which Apollo mission first sent a crew into orbit around the Moon?|Apollo 8|Were its astronauts supposed to land on the Moon during that mission?|No. They orbited the Moon and returned to Earth without attempting a landing.
What ancient writing system was deciphered with help from the Rosetta Stone?|Egyptian hieroglyphs|Why was the Rosetta Stone useful to people trying to decipher it?|It presents versions of the same decree in scripts including an already readable Greek version.
What is the name of the large Roman amphitheater in the center of Rome?|The Flavian Amphitheatre, better known as the Colosseum.|Why are there many tunnels and chambers below the arena floor?|They provided space for services, equipment, animals, and people involved in the spectacle above.
What city was buried in the eruption of Vesuvius in the year 79, alongside Herculaneum?|Pompeii|Why did plaster casts made at Pompeii reveal poses of some eruption victims?|Workers poured plaster into voids left inside hardened ash as the bodies decayed.
Which civilization built the elaborate terraced city above the Urubamba Valley known as Machu Picchu?|The Inca built it.|How did terracing help make a steep Andean settlement practical?|It created flatter surfaces for cultivation and construction while helping manage drainage and erosion.
What writing material was made from a reedlike plant and widely used in ancient Egypt?|Papyrus was made from strips of the plant's inner stalk.|How does papyrus differ from parchment?|Parchment is prepared animal skin, not a sheet pressed from plant strips.
What is cuneiform named for?|The wedge-shaped marks in its signs.|What surface did scribes commonly use for cuneiform documents?|They often pressed the signs into tablets of damp clay.
What ancient Greek city gives its name to the sporting site of the original Olympic Games?|The games were held at Olympia.|Was Olympia the same place as Mount Olympus?|No. Olympia is a site in the western Peloponnese; Mount Olympus is a mountain much farther north.
What does an archaeologist mean by stratigraphy?|The study of layers and the way they relate at a site.|If layers have not been disturbed, which tend to be older, the lower ones or the upper ones?|Lower layers generally accumulated before the layers above them.
What kind of vessel carried cargo and passengers on many old European canals?|A canal barge, often pulled from shore before engines took over.|What made a canal towpath useful?|It let people or animals walk beside the canal and pull a boat along with a line.
Why was the public reading room significant to early libraries?|It gave readers a place to use shared books without each person buying a copy.|What is a manuscript in a collection of books made before printing?|In that context, it is a document written by hand.
Why do many old timber-frame buildings have diagonal braces visible in the walls?|The braces help prevent rectangular frames from leaning sideways into a parallelogram.|What is wattle and daub used for in some timber-framed buildings?|A woven network of branches supports a coating of mud or clay to fill wall spaces.
What is a flying buttress built to do?|It carries the sideways thrust of a tall wall or vault to an outer support.|Where might you see flying buttresses if you walk around a Gothic cathedral?|They are often visible outdoors as stone arches reaching from the upper wall to separate piers.
What distinguishes a dome from a barrel vault?|A dome curves over a central area in many directions; a barrel vault extends an arch along a length.|Why are there coffers recessed into the concrete dome of the Roman Pantheon?|They reduce material and weight while giving the ceiling a patterned surface.
What does the lock in a canal allow a boat to do?|It lets a boat move between stretches of water at different heights.|How does a lock raise a boat without lifting the boat mechanically?|Gates close off a chamber, then water flows into it until the boat floats at the higher level.
What makes a suspension bridge's main cables important?|They transfer much of the deck's load to towers and anchor points.|What shape must the deck of a long bridge avoid when wind pushes it unevenly?|It must resist twisting as well as vertical bending and side-to-side motion.
What feature gives a drawbridge its name?|A span can move out of the way to open a route below it.|Which movable bridge design raises the entire span roughly level between two towers?|A vertical-lift bridge raises the whole movable span rather than tilting a leaf.
What is a lantern room on a lighthouse?|It is the glazed enclosure near the top that houses the light.|Why put a distinct pattern of flashes on a navigational beacon?|Different flash patterns help crews distinguish one light from another.
What is a luthier's main craft?|Making or repairing stringed instruments such as violins, guitars, and lutes.|Why does a violin use a curved bridge rather than a flat-topped one?|The curve lets a bow reach one string without necessarily touching its neighbors.
What kind of tool is a burnisher in crafts such as printmaking?|A smooth tool that rubs with pressure to transfer or polish a surface.|How can hand burnishing help when printing a small relief block without a press?|Rubbing over the back of the paper presses it evenly against the inked raised surface.
What is the work of a cooper?|Making or repairing wooden barrels and similar containers.|What holds the curved pieces of a traditional wooden cask together?|Hoops fit tightly around the wooden staves and compress the joints.
What is a loom used for?|It holds threads under tension while other threads are woven across them.|Which direction is called the warp on woven fabric?|Warp threads run lengthwise on the loom; the weft crosses them.
What does the word 'batik' describe?|A textile technique in which wax protects selected areas from dye.|Why might batik fabric be dyed and waxed more than once?|Successive passes keep earlier colors in chosen areas while adding other colors elsewhere.
What's the point of soaking dry clay before recycling it in a ceramics studio?|Water lets unfired clay break down and return to a workable mixture.|Will fired pottery turn back into usable soft clay if it sits in water?|No. Firing permanently changes the material; the piece can be crushed but won't turn back into plastic clay.
How does a potter throw a bowl?|They shape clay with their hands while it spins on a wheel.|What does throwing clay 'off center' do to the finished wall?|It can leave the wall uneven as the high and low points rotate past the potter's hands.
How is a relief print different from an intaglio print?|Relief prints transfer ink from raised areas, while intaglio prints use ink held in recessed marks.|Why dampen paper for some intaglio printing processes?|It makes the paper more pliable so pressure can push it into the inked recesses.
What's distinctive about a pop-up book's paper construction?|Folds and linkages use the motion of opening a page to raise shapes from its surface.|Why test a pop-up model gently before gluing the final version?|You can find spots that collide or fold the wrong way without damaging the finished materials.
What does a bookbinder call the folded group of sheets sewn together with other groups?|A signature, sometimes called a gathering.|Why is grain direction important when folding book paper?|A fold parallel to the grain is usually cleaner and less prone to cracking or resisting the fold.
What is letterpress printing's basic method?|It presses an inked raised surface onto paper to transfer the image.|Why would type be arranged in reverse on a printing plate?|The transfer to paper reverses the image so the printed text reads in the intended direction.
What does a shutter do on a camera?|It controls how long light reaches the sensor or film for an exposure.|Should a photographer use a shorter or longer exposure time to freeze a fast-moving subject?|A shorter exposure time usually reduces movement blur.
What do people mean by 'white balance' in photography?|It is an adjustment that compensates for the color of the illumination.|Why might an indoor photo look orange if the camera does not compensate?|Warm light from the lamps can give most of the scene, including neutral objects, an orange cast.
What is a light meter used for when making a photo?|It measures light to guide choices about exposure.|Can a dark subject and a white subject reflect different amounts of light under the same lamp?|Yes. Their different reflectances can produce different meter readings even under equal illumination.
Why is a camera tripod useful for a time-lapse?|It keeps the viewpoint steady between frames.|When a time-lapse plays many frames per second, how does that change the appearance of slow events?|Long pauses between the recorded frames are compressed, so changes such as a flower opening look faster.
What kind of material is gesso used as by a painter?|It is a preparatory coating for a painting surface.|What is an advantage of priming a canvas before painting?|It can give the paint a suitable grip and keep it from soaking directly into the fibers.
What is veneer in furniture making?|A thin layer of wood applied to another surface.|How can a cabinet use a thin decorative wood without being made entirely of that wood?|Lay matching veneers over a stable backing board, keeping their visible grain aligned as planned.
What is marquetry in woodworking?|It uses fitted pieces of veneer to make a decorative picture or pattern.|How does a contrasting wood color help a marquetry artist?|It makes neighboring shapes distinct without adding paint or drawing a border.
"""


_APPLIED = """
What does an alternator convert?|It turns mechanical motion into electrical energy as magnets and coils move relative to one another.
Does a passive transformer work with steady direct current?|No. A steady current in its primary winding does not create the changing magnetic field needed for sustained output.
What can a heat sink do for a small electronic component?|It spreads heat over a larger surface so it can pass more readily into the air.
Why is a bicycle chain made from many hinged links?|The links can transmit a pull while bending around the chainrings and sprockets.
Why are pneumatic tires inflated rather than made of solid rubber?|The enclosed air supports the load while letting the tire deform over bumps.
Can a single fixed pulley reduce the force needed to lift a load at constant speed?|An ideal single fixed pulley changes the direction of the pull, not the amount of force needed.
What is the use of a mechanical ratchet on a hand tool?|It lets the tool turn a part on one stroke and return freely on the other stroke.
Why does a funnel make it easier to pour grains into a narrow neck?|Its wide inlet catches grains, and its sloped sides guide them into the smaller opening.
What is the difference between a ball bearing and a plain sliding bearing?|A ball bearing lets contact surfaces roll past one another, while a plain bearing lets surfaces slide.
What is the job of a flywheel in a machine?|Its rotational inertia stores motion and helps smooth short changes in speed.
What distinguishes an insulation layer from a heat source?|Insulation slows heat transfer; it does not supply energy to warm the object on its own.
How does a double-pane window reduce heat loss?|The sealed gap between the panes reduces transfer compared with a single thin sheet of glass.
Why can plastic wrap cling to a smooth bowl without glue?|Close contact and sometimes static charge can help the thin flexible film stay in place.
What is an example of a distance that can be found from an echo?|A sonar system can estimate how far away the seabed is from the sound's round-trip time.
How does polarization reduce glare reflected from a wet road?|A correctly oriented filter blocks much of the light polarized by shallow-angle reflection from the road.
What is the practical advantage of a retroreflective strip on a bag?|It directs much of a vehicle's headlight beam back toward the vehicle, where the driver can see it.
Why is sound muffled when I close a thick door?|The door and its seals interrupt the air path, and the material reduces transmission of some vibrations.
Why can a low-pitched sound carry through a wall more readily than a higher sound?|Low frequencies are often harder for ordinary walls to block, though the exact behavior depends on the wall.
What makes a paper clip attracted to some fridge magnets?|Most paper clips are steel, which is ferromagnetic and is drawn to the magnet.
Is all metal attracted strongly to an ordinary magnet?|No. Many metals, such as aluminum and copper, are not strongly attracted.
Why might iron rust faster near the sea?|Moist salty air can leave a conductive layer on the surface that speeds corrosion.
Why does stainless steel generally rust less readily than ordinary steel?|Chromium in the alloy can form a thin protective oxide layer on its surface.
Why does salt seem to disappear in water but return if the water evaporates?|The salt dissolves into the water and remains behind when the water leaves as vapor.
Why does cracking the lid on a warm container make condensed droplets collect less often on it?|Letting moist air escape leaves less vapor to condense on the cooler lid.
Could a freezer dry a piece of ice without the ice melting?|Yes. Some ice can slowly become vapor directly by sublimation.
Is steam you see rising from a warm mug usually water vapor alone?|The visible cloud consists mainly of tiny liquid droplets after vapor cools and condenses.
Why does water sometimes bead on a waxed surface?|Water molecules pull together and do not spread readily over the wax.
Why can a drop of soap help water spread over a greasy surface?|The soap lowers surface tension and helps water interact with oily material.
What is one reason sand drains faster than clay after rain?|The gaps between sand grains tend to be larger, so water can flow through them more readily.
Why can watering deeply wet more of a plant's root zone than frequent surface misting?|Giving water time to soak in can carry moisture below the thin layer that misting wets.
Can seeds begin to sprout before a green shoot appears?|Yes. A young root often emerges before any shoot becomes visible above the soil.
Where does an onion store much of the food that supports regrowth?|Its fleshy leaf bases form a storage bulb below the surface.
What plant structure makes potatoes different from sweet potatoes?|Potatoes are swollen stems called tubers; sweet potatoes are swollen storage roots.
What do tiny openings on a leaf surface let the plant exchange?|Stomata let gases pass between the leaf and surrounding air, including carbon dioxide and water vapor.
How do wind-pollinated plants get pollen from one plant to another?|Air currents carry released pollen grains to receptive flowers or cones.
What does an annual plant finish within one growing season?|It completes its life cycle, typically germinating, flowering, making seed, and dying in that season.
How can a plant spread without making seed?|It may grow new plants from runners, bulbs, or other vegetative parts.
What turns a leaf into a simple indicator of water stress?|Its loss of firmness and drooping can indicate low water pressure inside the cells, although heat and other causes also matter.
Can chlorophyll look green without releasing green light of its own?|Yes. It absorbs red and blue light more effectively and reflects or transmits more green light.
What helps keep soil from washing off a slope during rain?|Plants and ground cover slow runoff and roots help hold soil in place.
What is respiration in the cellular sense?|It is a process cells use to release usable energy from nutrients.
Which are muscles attached to if they make a joint bend, the bone or the cartilage surface?|Skeletal muscles typically connect to bones through tendons and pull across the joint.
How does a tendon differ from a ligament?|A tendon usually attaches muscle to bone; a ligament connects bone to bone at a joint.
What does cartilage do in many moving joints?|It covers bone ends with a smooth surface that helps distribute load and reduce friction.
What is the difference between a pupil and an iris?|The pupil is the opening admitting light; the iris is the colored tissue that changes its size.
Why are human fingertips good at telling nearby points of touch apart?|They have a dense supply of touch receptors with relatively small sensing areas.
Why does a room sometimes seem cooler after a fan is turned on even when its thermometer barely changes?|Moving air carries away body heat faster and helps moisture evaporate from the skin.
What is an advantage of blinking even when there is no dust nearby?|It spreads the tear film that moistens the eye's surface.
What is the pressure difference at the top and bottom of a deep pool due to?|Water pressure increases with depth because more water weighs down from above.
Why can a deep-sea animal suffer harm when brought to the surface too quickly?|The pressure drops as it rises, which can drastically expand gases in tissues or gas-filled organs.
How does a swim bladder help many fish hold their depth?|Adjusting gas in the bladder changes buoyancy without requiring constant swimming up or down.
Why is a shell a good clue that a snail belongs among mollusks but not enough to identify the species?|Many related species make shells, and you need finer features such as shape, markings, and anatomy to distinguish them.
What is the purpose of a nest for many birds after chicks are hatched?|It can support and shelter the young until they can leave, though some chicks depart very soon after hatching.
Why can birds often perch without tightly squeezing a branch on purpose?|Tendons in the feet can tighten the grip as the joints bend under body weight.
How is a mammal's hair different from a bird's feather in basic structure?|A hair is usually a single filament; a typical feather has branching structures from a central shaft.
What information does an animal trackway give that a single footprint cannot?|The spacing and sequence show its direction and can help estimate its gait.
What is the role of the mantle in a shell-producing mollusk?|Tissue in the mantle secretes material used to build and maintain the shell.
Why is an earthworm after rain easier to see on paving than in a garden bed?|Its body contrasts with the smooth hard surface and isn't hidden by soil or litter.
Why can evergreen leaves feel more leathery than many thin summer leaves?|Some have thick, durable structures and a waxy surface that help them persist through harsher conditions.
What is a lichen in basic terms?|It is a close association of a fungus with a photosynthetic partner such as a green alga or cyanobacterium.
Why do salt marshes flood regularly without becoming freshwater swamps?|Tides bring in salty or brackish water, and their plants tolerate it.
What allows a dune to change shape even without rain?|Wind can lift and carry grains from one side and deposit them on the other.
How might a gravel bar appear in the middle of a wide river?|As the water slows locally, it may leave behind sediment it can no longer carry.
What is an oxbow lake shaped by?|A river bend can be cut off when the river finds a shorter route, leaving a curved body of water.
What is a spring, geologically speaking?|It is a place where groundwater flows naturally out onto the surface.
What does a well reach below ground when it supplies water reliably?|It reaches a saturated zone or aquifer that can feed water into the opening.
Is melting ice the only way a glacier changes length?|No. The balance of snow accumulation, ice flow, melting, and losses such as calving all contribute.
How does fresh snow make a winter landscape quieter?|The air spaces in porous snow can absorb parts of the sound rather than reflecting them strongly.
Why do two coasts at the same latitude sometimes have different climates?|Ocean currents, prevailing winds, elevation, and nearby land masses can differ.
What does a weather vane show that an anemometer typically doesn't?|A vane indicates wind direction; an anemometer measures wind speed.
Why will the Moon weigh the same on two different days even if the visible crescent changes?|A changing phase changes illumination, not how much matter the Moon has or its gravitational interaction.
What is the difference between sunrise and the start of twilight?|Twilight begins when scattered sunlight brightens the sky before the Sun reaches the horizon.
Why do stars near the horizon often twinkle more than stars high overhead?|Their light passes through more turbulent atmosphere on its way to your eyes.
How can a satellite keep moving around Earth without an engine running continuously?|It moves forward as gravity bends its path, so it continually falls around Earth rather than straight down.
What is meant by the apparent brightness of a star?|It is how bright the star looks from where it is observed, not how much energy it emits overall.
Why can an eclipse sometimes be total in one town and partial in another?|The towns can sit in different parts of the shadow, with one in the darkest central region and the other in the outer region.
What is a natural satellite?|It is a natural object orbiting a larger body, such as a moon orbiting a planet.
What distinguishes a comet's tail from its solid center?|Tails are outflows of gas or dust, while the nucleus is the solid icy and dusty body.
What creates a sonic boom?|Pressure disturbances from a supersonic object pile into shock waves that can reach a listener as a boom.
What keeps a drop on a spider's web from falling immediately?|Adhesion to the strand and surface tension in the droplet can hold it until its weight becomes too large.
Why can a hot-air balloon rise without flapping anything?|Heating the enclosed air reduces its density, so the balloon can displace cooler air that weighs more than it does.
How can you see something behind you using a flat mirror?|Position the mirror so light from the object reflects into your eyes.
What distinguishes a real image projected onto a screen from a mirror's virtual image?|Real light rays converge at the screen; a virtual image only appears to originate from behind the mirror.
How does a convex security mirror show more of an aisle than a flat one?|Its outward curve reflects light from more directions into the viewer's field of view, at the cost of smaller images.
How can a thermometer work without electronics?|A liquid in a narrow tube expands or contracts with changing temperature, moving against a printed scale.
Why does a guitar body amplify a string's weak vibration?|The resonating body and the air inside it move more air than the narrow vibrating string alone.
Why can two instruments play the same note yet sound quite different?|Their sounds have different mixtures of overtones and different patterns of attack and decay.
What does a metronome's louder first beat usually help you locate?|It marks the start of each group of beats, often the first beat of a measure.
How does a mute change a brass instrument's sound?|It changes the way the air column couples to the outside and alters which frequencies come through strongly.
Why put felt pads under a chair's legs?|They reduce scraping noise and help prevent hard chair feet from scratching the floor.
How can a magnet and coil create an electric signal in a simple pickup?|Motion changes the magnetic flux through the coil, inducing a voltage.
Why doesn't a prism always split light into a full rainbow?|It can only separate wavelengths already in the beam; light of a single wavelength is merely deflected.
What does a translucent lampshade do that a clear window does less of?|It scatters transmitted light, blurring any clear image of the source behind it.
Why are the blades of a fan tilted rather than flat in the plane of rotation?|Their angle pushes air along the fan's axis as the blades sweep around.
What is static friction, in the sense of a box not yet sliding?|It is the contact force that resists the start of relative motion between the box and surface.
Why do wide tires leave less deeply cut tracks on soft ground under some loads?|A larger contact area spreads the load, lowering the pressure on the ground.
What does elastic deformation mean when bending a ruler?|It returns to its original shape once the load is removed, as long as the elastic limit wasn't exceeded.
What makes a clamp useful for gluing two pieces of wood?|It keeps the joining surfaces in contact and limits movement while the adhesive sets.
Why do you use a pilot hole before driving a screw into some pieces of wood?|It guides the screw and reduces the risk of splitting by removing some wood in its path.
What is a washer doing under the head of a bolt in a soft surface?|It spreads the clamping load so the bolt head is less likely to dig in.
Why does a worm gear often let a small input turn a shaft very slowly?|One turn of the worm advances the wheel by only a small number of teeth, providing a large speed reduction.
What makes a spirit level indicate that a shelf is horizontal?|The air bubble sits between its center marks when the curved tube is level.
What is the purpose of the rubber rings around a watertight container lid?|They compress at the joint to close small gaps through which water might pass.
Why are some reusable shopping bags stitched with crossed lines at the handles?|Extra stitching can spread the load across a larger area of fabric rather than a single seam line.
What is a cross-section of a piece of fruit?|It is the shape exposed by cutting across the fruit, showing interior features such as seeds.
How can two similar-looking leaves belong to different plant species?|Shape alone may be shared. Features such as edge, veins, arrangement, flowers, and fruit can be diagnostic.
Why might a seed be enclosed in a fleshy fruit?|Animals may eat the fruit and carry or release the seeds elsewhere, helping to disperse them.
Where in a grass plant does new leaf growth often occur, near the base or at the tip?|Many grasses grow from tissue near the base, which helps them recover after the tips are clipped.
Why can an aquarium mirror make a fish appear to have a neighbor where there isn't one?|The mirror reflects the same fish back from a virtual position beyond the glass.
What is a useful reason to use a collection tray beneath a plant pot?|It catches water that drains from the bottom and protects the surface below.
Does a plant's yellowing leaf prove the plant hasn't had enough water?|No. Too much water, age, nutrient issues, and other conditions can also turn leaves yellow.
Why might a thin plastic bottle dent inward after being closed while still warm?|As the trapped air cools and pressure inside falls, outside air can squeeze the bottle inward.
Is a large lake always warm all the way down by the end of summer?|No. It can have a warm mixed layer at the top and much colder water below it.
What does the 'lee side' of a hill mean in a wind forecast?|It is the side sheltered from the prevailing wind, downwind of the hill.
Why can a metal handle become warm while only the far end of a pan sits on a hot surface?|Thermal energy can travel through the metal from the hot part to the handle by conduction.
What does alternation of wet and dry cycles do to soil that contains swelling clay?|It can make the ground expand when wet and shrink or crack as it dries.
"""


_REASONING = """
A card says upper shelf, but another instruction says keep this box below eye level. What should I resolve first?|Find out which instruction governs this box, or ask the person who labeled it, before choosing a shelf.
A hallway has three doors. One is locked and one leads outside. Does that mean the third is open?|No. The description doesn't say whether that third door is open or closed.
The gym is closed every Monday. The sign says it is open tomorrow. Can today be Sunday if both signs are accurate?|No. Sunday would make tomorrow Monday, a day the gym is closed.
An order was packed before it was labeled and labeled before it was loaded. Which came first, packing or loading?|Packing came first, because labeling had to happen between packing and loading.
The blanket is in the basket, and the basket is under the desk. Where is the blanket in relation to the desk?|It is under the desk, inside the basket.
The blue folder is thicker than the orange one, and the orange one is thicker than the green one. Which is thinnest?|The green folder is thinnest of the three.
Every ticket in the first tray has a stamp. My ticket has a stamp. Must it come from that tray?|Not necessarily. A stamp could also appear on tickets from other trays.
Every ceramic tile in a box is glazed. One piece in the box is unglazed. Could that piece be ceramic under the stated rule?|No. Any ceramic piece in that box would have to be glazed.
A route sheet says to turn right immediately after the pond. I turned before I got to the pond. Did I follow the instruction?|No. You turned too early; the pond should come before the right turn.
A trade accepts red tokens or silver tokens, including both. I have one of each. Does the rule forbid the combination?|No. The rule explicitly allows a mix of the two.
The shorter of two ladders is heavier. Does that prove any shorter ladder is heavier than a taller one?|No. One example about two ladders isn't a general rule relating weight to height.
The rule says feed the cat only if the bowl is empty. The bowl is empty. Does the rule require me to feed the cat?|No. An empty bowl makes feeding permissible under that rule, but the wording does not make feeding mandatory.
Mia can bring either a rake or a spade, but not both. She brought the rake. Does she still need to bring the spade?|No. The rule permits just the rake and rules out bringing it together with the spade.
Buses using the bridge are marked with a star. A van has no star. Does that tell us whether vans can use the bridge?|No. The marking rule applies to buses; it doesn't say whether a van may cross.
The clock struck the hour after I switched off the radio but before I opened the window. Was the window open at the instant of the chime?|Under that sequence it had not yet been opened.
Three chairs are in a row. Tia is between Sol and Kim. Which person's chair is in the middle?|Tia's chair is in the middle.
A chessboard is rotated half a turn. Does a square change from a light square to a dark one?|No. It changes its position relative to you but keeps its own color.
The tip of an arrow points east. If I turn the arrow a quarter turn clockwise on a north-up map, where will it point?|It will point south.
I fold a square in half by lining up opposite edges, not corners. What shape is the folded outline?|It is a rectangle with one side half as long as the original square's side.
Can a triangle have three angles of seventy degrees in ordinary flat geometry?|No. Those angles would total two hundred and ten degrees instead of one hundred and eighty.
If I double all the side lengths of a flat design, how does its area change?|Its area becomes four times as large.
If a cube and a sphere take up equal volumes, must they have the same surface area?|No. Equal volume does not require equal surface area; in this comparison the sphere has less.
A round table has a circumference of about three meters. Is its radius closer to half a meter or one and a half meters?|Closer to half a meter. The diameter is about one meter, and the radius is half of that.
The long side of a rectangular banner is twice the short side. If the short side is a meter, what is the banner's perimeter?|It is six meters around: one plus two plus one plus two.
I cut one corner off a square with a straight line connecting two neighboring sides. How many sides does the larger remaining piece have?|It has five sides: four pieces of the old boundary plus the new cut edge.
Two circles have the same center and different radii. Can their edges cross?|No. The edges stay at different distances from the shared center.
Can a four-sided shape have exactly three right angles in flat geometry?|No. Three right angles leave ninety degrees for the fourth angle, so it would also be right.
When a point is reflected across a line, what happens to its perpendicular distance from the line?|The distance stays the same, but a point not on the line moves to the other side.
A rectangle is ten centimeters wide and doesn't change width. If I add one centimeter to its height, how much area do I add?|Ten square centimeters, from the extra strip one centimeter tall and ten wide.
How many right angles do you turn through to come back to the same direction?|Four right angles make one full turn.
Two walks finish at the same point. Does that guarantee they covered the same total distance?|No. The routes can have different lengths even if they end in the same place.
The north trail goes from the lake to the ridge. The south trail meets it halfway. Does that mean the south trail itself is half as long?|No. Halfway describes the meeting point on the north trail, not the length of the other trail.
A map says one centimeter is two kilometers. How far does a four-centimeter straight line on that map represent?|The map distance represents eight kilometers.
I walk west to the first junction and then turn right. Which direction am I heading?|North, because north is on your right when you face west.
What happens to the fraction of your route already finished if the portion left is the same length as the portion behind you?|You've covered exactly half of the route.
I buy three notebooks for two dollars apiece and pay with a ten. How much change should I get before tax?|Four dollars in change, since the notebooks cost six dollars altogether.
Two bulbs use six watts each while lit. What's their total draw if both are on?|Together they draw twelve watts while lit.
A display dims from eighty percent brightness to sixty percent brightness. How many percentage points did it drop?|It dropped twenty percentage points.
If a jar held eight marbles, and half were blue, how many weren't blue?|Four marbles were colors other than blue.
A photo trip takes two hours including a fifteen-minute break. How much time is left for the rest of the trip?|One hour and forty-five minutes remains after subtracting the break.
A strap has five loops spaced three centimeters apart. How far is the first loop from the last?|Twelve centimeters, because there are four spaces between the five loops.
A twenty-minute show has a different illustration every five minutes, starting at the beginning. How many illustrations appear before it ends?|Four. They appear at the start and at five, ten, and fifteen minutes.
A handout is arranged in stacks of six. I need nineteen handouts. Is opening three stacks enough?|No. Those stacks supply eighteen, so you need one more handout.
An empty cart weighs five kilograms and a parcel weighs seven kilograms. How much do they weigh together?|The loaded cart weighs twelve kilograms.
A market stand sold a third of twelve peaches before lunch. How many peaches were left?|Eight peaches remained; it sold four before lunch.
A runner covers one kilometer each lap and then runs half a lap more after the fourth lap. What distance is that?|It is four and a half kilometers.
A pump fills three identical jars per minute. How long does it take to fill fifteen jars at that pace?|Five minutes, assuming it keeps the same pace.
A playlist has six songs that are each three minutes long. Can it fill a twenty-minute slot without repeating or adding anything?|The songs total eighteen minutes, so two minutes would remain.
A workbench needs a clearance of seventy centimeters. The available gap is sixty-five. How short is the gap?|It is five centimeters too narrow.
If a price falls by ten percent and then rises by ten percent, is it back at its starting value?|No. The rise is calculated from the lower price, so the ending price is slightly below the starting price.
If I cut a string into four equal parts, how much string is in one part?|Each part is one quarter of the original length, ignoring any loss from the cuts.
If two groups of students have the same average score but different sizes, is the combined average still the same?|Yes. Combining groups with identical means leaves that mean unchanged.
A bag contains two green and six yellow marbles. Which color is more likely on a random draw?|Yellow is more likely because six of the eight marbles are yellow.
If two fair coins are flipped independently, what's the chance that they both land heads?|The chance is one in four: one half times one half.
A fair die has six faces. Is rolling a number below three as likely as rolling a number above three?|No. There are two results below three and three results above it.
A calendar display uses the letters M, T, W, T, F. Why could a label of just T confuse me?|It could mean Tuesday or Thursday.
What word completes this instruction: 'Bring your coat, it's cold outside,' if I want an explicit cause between the two thoughts?|Use 'because': 'Bring your coat because it's cold outside.'
In 'Only Alex borrowed the hammer,' who else is allowed by the wording to have borrowed it?|Nobody else; 'only Alex' restricts the borrowers to Alex.
Does 'not all the dishes are clean' mean none are clean?|No. It only guarantees that at least one dish isn't clean.
If a poster says the room has no more than eight seats, is a room with exactly eight seats consistent with the claim?|Yes. The limit is inclusive, so exactly eight seats is allowed by the wording.
In the sentence 'She told her sister that she was late,' which person does the last 'she' refer to?|It could refer to either sister without more context.
What makes 'literally freezing' a stronger claim than 'freezing' in ordinary conversation?|Literally freezing asserts that something really is at or below its freezing point, not just that it feels very cold.
If I wrote 'the concert starts at six' under a heading dated last week, should I assume it refers to this week's show?|No. The heading gives it an earlier context; check which date the announcement meant.
What is the likely intended meaning of a sign that says 'quiet reading area' without a verb?|It identifies a space for reading and asks people to keep noise low.
In 'I didn't say the shelf was empty,' can the stress on one word change the implied meaning?|Yes. Stress on 'I' can suggest someone else said it, while stress on 'empty' can suggest a weaker description.
If tomorrow is Thursday, what was the day before yesterday?|The day before yesterday was Monday.
Can two people be on different local dates at exactly the same instant?|Yes. Local clocks sometimes reach midnight on different schedules in different time zones.
My train arrives fifteen minutes before my connection leaves. It takes seven minutes to change platforms. How much spare time do I have?|Eight minutes, assuming the trains run on schedule.
A meeting is moved from Tuesday to Thursday of the same week. How far has it moved?|It was moved two days later.
Someone promises to arrive before noon. Is noon itself before noon?|No. Noon is the boundary, not a time earlier than it.
At ten past two, is the minute hand before or after the number two on a standard clock face?|It is exactly at the two, since each numeral marks five minutes.
At six o'clock exactly, how far apart are the hands of an ordinary clock by their smaller angle?|They are opposite, separated by one hundred eighty degrees.
If it is one hour later here than where my friend is, what time is it there when it is three here?|It is two o'clock where your friend is.
A timer counts down thirty seconds, pauses for five seconds, then goes for ten more seconds. How much countdown time has passed?|Forty seconds came off the timer; the pause used wall-clock time but not countdown time.
Can a clock that runs five minutes fast still tell me the duration between two readings?|Yes, if it maintains a constant five-minute offset and otherwise ticks at the correct rate.
A midday pause ends at one fifteen. It began at twelve forty-five. How long did it last?|It lasted thirty minutes.
A store only sells ribbon in whole meters. I need two and a quarter meters. What is the smallest length I can buy in one piece?|Three meters is the smallest whole-meter length that reaches the requirement.
If I send a note every other day starting Monday, on which day is the third note sent?|The third note goes out on Friday, after Monday and Wednesday.
If the tree is twice as tall as the fence, is its shadow always twice as long?|Only with comparable conditions, such as the same Sun angle and a level surface; it isn't guaranteed on uneven ground.
Is a four-to-one scale model larger or smaller than its reference object?|It is larger. Four units on the model represent one unit on the real object under that scale convention.
One jar is half full and another is a quarter full. Which contains more if I don't know their sizes?|There isn't enough information; the quarter-full jar could be much bigger.
If I turn a photo frame over, is its back now visible or has the frame changed size?|Turning it over reveals the back without changing its dimensions.
Suppose all the dots in a pattern are moved up by an inch. How far apart are two dots that were three inches apart?|Still three inches apart; translating the whole pattern doesn't change internal distances.
One route is shorter in distance but takes longer. Does that contradict what speed means?|No. Moving more slowly or stopping on the shorter route can make its travel time longer.
Two equally long strings run along different sides of a doorway. One goes diagonally and the other straight up. Can I assume both reach the same height?|No. A diagonal length generally covers less vertical height than the same length oriented straight up.
If a drawing retains proportions while growing larger, can a circular feature become oval?|No. Uniform scaling preserves circles; an oval would indicate unequal stretching or another change.
What can I conclude from a single tulip blooming before all the daffodils in one garden?|That tulip bloomed first in that observation, not that tulips always bloom before daffodils.
A checkerboarding rule alternates two colors along every row. If the first and fourth squares in a row have the same color, was that rule followed?|No. Three steps in an alternating pattern would put the fourth square in the other color.
I add red beads to a necklace without removing any blue beads. Can the fraction of blue beads still go down?|Yes. The number of blue beads stays fixed while the total number of beads grows.
If I change the unit of a measured length from meters to centimeters, does the actual length change?|No. The numerical value changes because centimeters are smaller units, but the underlying distance stays the same.
If a sign says 20 volunteers and only half are on the morning shift, how many work in the morning?|Ten volunteers work that shift if the total is twenty and exactly half are assigned there.
My clock shows eight thirty and the second hand is at twelve. How many minutes past eight are shown?|It shows thirty past eight; the second hand marks the start of the minute.
Is a fence around only three sides of a yard enough to prove the fourth side is unprotected?|No. A wall or another barrier might protect the fourth side.
A shelf holds books labeled one through nine with no numbers skipped. How many labels mark odd numbers?|Five labels are odd: one, three, five, seven, and nine.
A label's width is less than a box's width but its height is greater than the box's height. Does it fit upright within that side without folding?|No, because the label is too tall despite being narrow enough.
The recipe serves six and I am cooking for nine at the same portion size. What factor should I multiply quantities by?|Use one and a half times the original quantities.
If fourteen bicycles each have two wheels, how many wheels are represented in all?|Twenty-eight bicycle wheels.
Can a room be both colder than the hallway and warmer than outside?|Yes. Its temperature can sit between the warmer hallway and the colder outdoors.
A basket is either in the attic or in the closet, and I checked the attic thoroughly. Where must it be under those assumptions?|It must be in the closet if those are the only possibilities and it isn't in the attic.
A book's index lists pages ten through fourteen inclusive. How many pages does that reference span?|It spans five pages, including both ten and fourteen.
I can carry either a wide box or a long tube through a square opening. What measurement matters for the tube if I can point it straight through?|Compare the tube's outer diameter with the opening; its length matters for maneuvering before and after it passes through.
The instructions say to sign after reviewing every item. I've reviewed all but one. Should I sign yet?|Not under those instructions. Review the remaining item first.
If a coin starts on a table and I put it in a jar that remains on the table, is the coin still touching the table?|No. It can still be supported by the table indirectly, but the jar separates them.
My dictionary files words alphabetically. Does 'brass' come before 'bread'?|'Brass' comes first; the first different letters are a and e.
A stack of cards has a diamond between two clubs. Is that enough to say the diamond is on top of the stack?|No. In that order another card is above the diamond.
A pipe worker marks four equal sections along a two-meter pipe. What is the length of one section?|One section is half a meter long.
A crate is three times heavier when full than when empty. If the empty crate is two kilograms, how much do its contents weigh?|The contents weigh four kilograms: the full crate weighs six, minus two for the crate.
The second speaker started before the first finished. Did their speaking intervals overlap?|Yes. Both were speaking between the second speaker's start and the first speaker's finish.
A seating plan leaves a blank row after every two occupied rows. After occupied rows one and two, which row is blank?|Row three is the first blank row.
The first draft has two hundred words. I remove fifty and add thirty elsewhere. How long is the revised draft?|The revised draft has one hundred and eighty words.
If an indoor sign points left but an outdoor sign points right, does one have to be wrong?|No. They may guide people from different starting positions or toward different destinations.
My route passes the library and then the pool. Where does the library come in a reverse trip along that same route?|You pass the library after the pool on the reverse trip.
A mixer adds a new part to a recording and keeps the original tracks. Did any original track have to be replaced?|No. Adding another track does not inherently replace any of the original tracks.
Two volunteers finish a joint task, and both say the other did more. Can both claims of doing strictly less be true under the same measure of work?|No. Under one consistent measure, neither person can have done strictly more than the other in both directions.
If all the books I'll donate are in one stack and I take a book from that stack, must I have taken a book I'm donating?|Not from that statement alone. It doesn't rule out additional books in the same stack.
A shelf bends less when I move a load closer to its support. Does that mean I reduced the load's weight?|No. You changed where the weight acts without necessarily changing the weight itself.
An exhibit is open fewer hours on Sunday than Saturday but more hours than Friday. Which day has the shortest opening?|Friday has the fewest open hours of the three.
I wrote sequential labels on a set of bags, but bag number seven is missing. Is that proof it was thrown away?|No. It could have been misplaced, moved, or never labeled despite the intended sequence.
Five friends plan to pair up for a game. Can everyone have exactly one partner without sharing partners?|No. Two full pairs leave one person unmatched.
I want to fence a square plot with sides of three meters each, leaving one meter open for a gate. What length of fence do I need?|You need eleven meters of fence around the twelve-meter perimeter, with the gap left open.
A tray is advertised as holding 'up to six' plates. Is the claim compatible with holding fewer than six?|Yes. Six is the stated maximum, so a smaller number is compatible with it.
I mixed three pieces of paper from each of five folders. Can I tell which folder a piece came from based only on the total count?|No. The total tells you there are fifteen pieces, not their individual origins.
A visitor is told that any bag smaller than a shoebox can stay in the room. Their bag is bigger. Does that alone say it cannot stay?|Not necessarily. The statement guarantees permission for smaller bags but does not by itself settle the rule for larger bags.
A line of four lockers numbers left to right from eight to eleven. What is immediately to the right of locker nine?|Locker ten is directly to its right.
"""


def _records(table: str):
    return (line.split("|") for line in table.strip().splitlines())


def _fact_groups():
    for table in (_FACTS, _EVERYDAY, _APPLIED, _REASONING):
        for question, answer in _records(table):
            yield ((question, answer),)
    for question, answer, followup, reply in _records(_CULTURE):
        yield ((question, answer), (followup, reply))
    for country, capital, region, language, landmark in _records(_PLACES):
        yield (
            (f"What is the capital city of {country}?", f"{capital} is the capital of {country}."),
            (f"Which country would I visit to see {landmark}?", f"You'd go to {country} to see {landmark}."),
            (f"Where in the world is {country}?", f"{country} is in {region}."),
            (
                f"Could you name a language spoken in {country}?",
                f"One language people speak in {country} is {language}.",
            ),
        )
    for line in _KNOWLEDGE.strip().splitlines():
        if "|" not in line:
            word_use = line == "WORD USE"
            continue
        name, clue, detail = line.split("|")
        if word_use:
            yield (
                (f"What does '{name.lower()}' mean?", f"It means {clue}."),
                (f"Could you use '{name.lower()}' in a sentence?", detail),
            )
        else:
            yield (
                (f"What is the name of {clue}?", f"That's {name}."),
                (f"Tell me one interesting fact about {name}.", detail),
            )
    tokens = _ELEMENTS.split()
    for atomic_number, (element, symbol) in enumerate(zip(tokens[::2], tokens[1::2], strict=True), 1):
        yield (
            (
                f"What symbol represents {element.lower()} on the periodic table?",
                f"The symbol for {element.lower()} is {symbol}.",
            ),
            (
                f"How many protons does a {element.lower()} atom have?",
                f"An atom of {element.lower()} has {atomic_number} protons.",
            ),
        )


def _normalized(text: str) -> str:
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def _order_key(text: str) -> bytes:
    return hashlib.sha256(text.encode()).digest()


@lru_cache(maxsize=1)
def _splits() -> dict[str, tuple[tuple[str, str], ...]]:
    groups = sorted(_fact_groups(), key=lambda group: _order_key(group[0][0]))
    seen_questions, seen_answers = set(), set()
    pairs = iter(groups)
    splits = {}
    for split, size in _SPLIT_SIZES:
        rows = []
        for group in pairs:
            for question, answer in group:
                q_key, a_key = _normalized(question), _normalized(answer)
                if not q_key or not a_key or q_key in seen_questions or a_key in seen_answers:
                    raise ValueError(f"Duplicate or empty QA bank row: {question!r}, {answer!r}")
                seen_questions.add(q_key)
                seen_answers.add(a_key)
                rows.append((question, answer))
            if len(rows) >= size:
                break
        if len(rows) < size:
            raise ValueError(f"QA bank split {split} needs {size} pairs, but only {len(rows)} remain")
        splits[split] = tuple(sorted(rows[:size], key=lambda pair: _order_key(pair[1])))
    return splits


def qa_pairs(split: str) -> list[tuple[str, str]]:
    """Return a fresh list of deterministic, split-disjoint QA pairs."""
    if split not in dict(_SPLIT_SIZES):
        raise ValueError(f"Unknown QA bank split: {split!r}")
    return list(_splits()[split])
