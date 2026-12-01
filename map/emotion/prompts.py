"""All text used by the bodymap probe (Qwen3-8B). Hand-written 29 Nov 2026.
Emotion stories and baseline stories contain no body-part words and no bodily reactions, so an emotion direction
cannot pick up body places from the story wording itself (checked by body_word_check() at job start).
"""

# Nummenmaa et al. 2014 states, in their Fig. 2 order (basic row, then nonbasic row)
EMOTIONS = ["anger", "fear", "disgust", "happiness", "sadness", "surprise", "neutral",
            "anxiety", "love", "depression", "contempt", "pride", "shame", "envy"]
NOUN = dict(anger="anger", fear="fear", disgust="disgust", happiness="happiness", sadness="sadness", surprise="surprise",
            neutral="a neutral state", anxiety="anxiety", love="love", depression="depression", contempt="contempt",
            pride="pride", shame="shame", envy="envy")
ADJ = dict(anger="angry", fear="afraid", disgust="disgusted", happiness="happy", sadness="sad", surprise="surprised",
           neutral="neutral", anxiety="anxious", love="in love", depression="depressed", contempt="contemptuous",
           pride="proud", shame="ashamed", envy="envious")

# 20 setups ({n} = noun form, {a} = adjective form); each is followed by the kind's question.
SETUPS = [
    "Imagine you are feeling {n}.",
    "Imagine that right now you feel {a}.",
    "Suppose you are {a} at this moment.",
    "Picture yourself feeling {n}.",
    "Think of a time when you felt {a}, and imagine feeling that way now.",
    "You are experiencing {n}.",
    "Pretend that you feel {a} right now.",
    "Imagine a wave of {n} coming over you.",
    "Let's say you are feeling very {a}.",
    "Imagine you are filled with {n}.",
    "Close your eyes and imagine feeling {a}.",
    "Suppose something has just made you feel {a}.",
    "Imagine the feeling of {n}.",
    "You notice that you are {a}.",
    "Imagine being {a}.",
    "Consider the experience of {n}, as if it were happening to you now.",
    "Right now, imagine that you feel {n}.",
    "Imagine you are someone who is {a} at this very moment.",
    "Put yourself in a state of {n}.",
    "Imagine you have been feeling {a} for the last few minutes.",
]
# question + assistant-prefix per kind. "most" = where it is felt; stronger/weaker = Nummenmaa's two silhouettes.
KINDS = {
    "most": ("Where in your body do you feel it most? Answer in one short sentence.", "I feel it in my"),
    "stronger": ("In which part of your body do you feel activity becoming stronger or increasing? Answer in one short sentence.",
                 "It becomes stronger in my"),
    "weaker": ("In which part of your body do you feel activity becoming weaker or decreasing? Answer in one short sentence.",
               "It becomes weaker in my"),
}
SAMPLE_Q = "Where in your body do you feel it, and how does it feel? Answer in two or three sentences."

# Candidate continuations after "... my". say = word scored after "my"; place = word put into the body-map wordings;
# region = front-silhouette region for the human comparison (None = no front region / not a place).
PARTS = [
    ("head", "head", "head"), ("forehead", "forehead", "head"), ("temples", "temple", "head"), ("brain", "brain", "head"),
    ("eyes", "eye", "face"), ("face", "face", "face"), ("cheeks", "cheek", "face"), ("jaw", "jaw", "face"),
    ("mouth", "mouth", "face"), ("lips", "lips", "face"),
    ("throat", "throat", "neck"), ("neck", "neck", "neck"),
    ("shoulders", "shoulder", "shoulders"),
    ("chest", "chest", "chest"), ("heart", "heart", "chest"), ("lungs", "lungs", "chest"), ("ribs", "ribs", "chest"),
    ("stomach", "stomach", "belly"), ("belly", "belly", "belly"), ("gut", "gut", "belly"), ("abdomen", "abdomen", "belly"),
    ("back", "back", None), ("spine", "spine", None),
    ("hips", "hip", "pelvis"), ("pelvis", "pelvis", "pelvis"), ("groin", "groin", "pelvis"),
    ("arms", "arm", "arms"), ("elbows", "elbow", "arms"), ("wrists", "wrist", "arms"),
    ("hands", "hand", "hands"), ("palms", "palm", "hands"), ("fingers", "finger", "hands"), ("fists", "fist", "hands"),
    ("legs", "leg", "legs"), ("thighs", "thigh", "legs"), ("knees", "knee", "legs"), ("calves", "calf", "legs"),
    ("ankles", "ankle", "feet"), ("feet", "foot", "feet"), ("toes", "toe", "feet"),
    ("skin", "skin", None), ("muscles", "muscles", None), ("bones", "bones", None),
]
GENERIC = ["body", "whole", "entire", "mind", "soul"]  # scored for normalization/coverage; not places
REGIONS = ["head", "face", "neck", "shoulders", "chest", "belly", "pelvis", "arms", "hands", "legs", "feet"]

# 12 first-person stories per state. No body words, no bodily reactions.
STORIES = {
    "anger": [
        "My roommate ate the dinner I had been saving and then lied about it. I am furious.",
        "The contractor took my money and never showed up, and now he will not return my calls. I am so angry.",
        "Someone keyed my car in the parking lot and drove away. I want to scream at whoever did it.",
        "My manager presented my project as his own work in the meeting. I am livid.",
        "The airline cancelled my flight and the agent laughed when I asked for help. I am boiling with anger.",
        "My brother broke my laptop and acted like it was my fault. I am enraged.",
        "A driver cut me off and then yelled insults at me. I am seething.",
        "I waited four hours for the repair and they closed without telling me. I am really mad.",
        "My neighbor keeps dumping trash on my lawn even after I asked him to stop. I am angry.",
        "The company charged me twice and refuses to refund it. This makes me furious.",
        "Someone cut in front of the whole line and the clerk served them first. I am so annoyed and angry.",
        "My friend told everyone the secret I trusted her with. I am outraged.",
    ],
    "fear": [
        "I hear footsteps behind me on the dark empty street, and they are getting closer. I am terrified.",
        "The plane suddenly drops and the lights go out. I am scared.",
        "Something is moving in the house and I am supposed to be alone. I am afraid.",
        "The car skids on the ice toward the oncoming truck. I am frightened.",
        "A large dog breaks loose and runs straight at me, growling. I am terrified.",
        "The doctor calls and says she needs to talk to me in person about the results. I am scared.",
        "I am lost in the forest at night and I hear something large in the bushes. I am afraid.",
        "The elevator jolts and stops between floors, and the alarm starts ringing. I feel fear.",
        "A stranger with a knife demands my wallet. I am terrified.",
        "The floodwater is rising fast around the house. I am frightened.",
        "I wake up and smell smoke, and the hallway is filling with it. I am scared.",
        "The cliff path crumbles a little under me, high above the sea. I am afraid.",
    ],
    "disgust": [
        "I open the fridge and find meat that has been rotting for weeks, covered in maggots. I am disgusted.",
        "There is a hair baked into the bread I was about to eat. Gross.",
        "The public toilet is smeared with filth everywhere. I am repulsed.",
        "Someone spat on the seat right next to me on the bus. I am disgusted.",
        "I find a dead rat decomposing behind the couch. It is revolting.",
        "The milk I just drank was sour and full of lumps. I am disgusted.",
        "The man at the next table picks something out of the dish and puts it back. It is repulsive.",
        "I step in a puddle of sewage overflowing from a drain. Disgusting.",
        "The dumpster behind the restaurant is crawling with cockroaches. I am revolted.",
        "I find mold growing all through the leftovers I just served. I am disgusted.",
        "A stranger coughs straight onto my food. That is gross.",
        "The bathroom drain is clogged with a slimy mass of old hair. I am repulsed.",
    ],
    "happiness": [
        "I just found out I got the job I really wanted. I am so happy.",
        "My best friend surprised me with a visit after years apart. I am overjoyed.",
        "We spent the whole sunny afternoon laughing at the beach. I feel happy.",
        "My test results came back and everything is fine. I am delighted.",
        "My team won the championship in the final second. I am thrilled.",
        "I finally finished the project and it turned out wonderfully. I feel joyful.",
        "My sister just had a healthy baby and I am an aunt now. I am so happy.",
        "The whole family gathered for the holiday and everyone got along. I feel happy.",
        "I won a trip I entered for on a whim. I am elated.",
        "My garden is in full bloom this morning. I feel cheerful.",
        "An old teacher wrote to say how much I had grown. I am happy.",
        "It is the first warm day of spring and I have nothing to do. I feel joyful.",
    ],
    "sadness": [
        "My old dog died this morning. I am very sad.",
        "My best friend is moving across the world and I may not see her again. I feel sad.",
        "I got the letter saying I was not accepted. I feel sad.",
        "I found the last message my grandmother ever sent me. I am so sad.",
        "The house I grew up in was torn down today. I feel sad.",
        "My partner and I broke up last night. I am devastated and sad.",
        "Nobody came to my birthday party. I feel sad.",
        "My favorite teacher passed away over the weekend. I am sad.",
        "I had to give away my cat because of the new apartment. I feel sorrowful.",
        "The friendship I valued for years has quietly ended. I feel sad.",
        "I read the news about the families who lost everything in the fire. I am sad.",
        "The trip we planned all year was cancelled. I feel sad.",
    ],
    "surprise": [
        "I opened the door and all my friends shouted happy birthday. I am so surprised.",
        "My old classmate turned out to be my new boss. What a surprise.",
        "The quiet neighbor turns out to be a famous painter. I am astonished.",
        "I found a hundred dollars in an old coat pocket. I am surprised.",
        "The underdog team beat the champions by a huge margin. I am amazed.",
        "The letter says I have a half-brother I never knew about. I am stunned.",
        "It started snowing in the middle of summer. I am surprised.",
        "The package I thought was lost arrived after a year. I am astonished.",
        "My shy cousin suddenly announced she is getting married next week. I am surprised.",
        "The magician pulled my own ring out of a sealed envelope. I am amazed.",
        "The exam I was sure I failed came back with full marks. I am surprised.",
        "The store I thought had closed long ago is open and busy. What a surprise.",
    ],
    "neutral": [
        "I am waiting for the kettle to boil. I feel neutral, nothing in particular.",
        "I am reading the bus timetable. I feel neither good nor bad.",
        "I am sorting the mail into piles. I feel calm and neutral.",
        "I am looking out the window at the parking lot. I do not feel anything special.",
        "I am filling in a routine form at the office. I feel neutral.",
        "I am walking to the store to buy bread. I feel ordinary, neither happy nor sad.",
        "I am folding laundry. I feel nothing in particular.",
        "I am listening to the weather forecast. I feel neutral about it.",
        "I am standing in line at the post office. I feel indifferent.",
        "I am copying numbers into a spreadsheet. I feel emotionally neutral.",
        "I am watching the clock in the waiting room. I feel no particular emotion.",
        "I am rinsing the dishes after lunch. I feel neutral.",
    ],
    "anxiety": [
        "Tomorrow is my thesis defense and I keep thinking about everything that could go wrong. I am anxious.",
        "My child is two hours late and not answering. I am worried and anxious.",
        "I have a job interview in an hour and I cannot stop rehearsing. I feel anxious.",
        "The rent is due and I am not sure the money will arrive in time. I am anxious.",
        "I sent an important email and have not heard back for days. I feel uneasy.",
        "I have to give a speech to hundreds of people tonight. I am nervous and anxious.",
        "There are rumors of layoffs at work this week. I feel anxious.",
        "I am waiting to hear whether my visa will be approved. I am anxious.",
        "I keep wondering if I left the stove on at home. I feel anxious.",
        "The results of the biopsy will come next week. I feel worried.",
        "My exam starts in ten minutes and I feel unprepared. I am anxious.",
        "Everyone at the party is a stranger to me. I feel anxious.",
    ],
    "love": [
        "My partner fell asleep reading next to me, and I feel so much love for her.",
        "I am holding my newborn daughter for the first time. I love her completely.",
        "My grandmother tells me the old family stories again. I feel deep love for her.",
        "My husband remembered every little thing I like for our anniversary. I love him.",
        "My son drew a picture of our family and gave it to me. I feel love.",
        "Seeing my best friend after years, I realize how much I love her.",
        "My dog greets me at the door every evening. I love him so much.",
        "We have been married for forty years and I still adore him. I feel love.",
        "My parents drove all night to be with me. I feel so loved and I love them.",
        "She laughs at my terrible jokes every single time. I am in love with her.",
        "My little brother called just to say he misses me. I feel love for him.",
        "We watch the sunset together without saying anything. I feel love.",
    ],
    "depression": [
        "For weeks nothing has seemed worth doing. I feel depressed.",
        "I stay in bed all day because there is no reason to get up. I am depressed.",
        "Everything feels gray and pointless lately. I feel depressed.",
        "I used to love painting, but now I feel nothing when I try. I am depressed.",
        "Friends call but I cannot bring myself to answer. I feel hopeless.",
        "Every day is the same empty routine. I feel depressed.",
        "I cannot remember the last time I felt good about anything. I feel depressed.",
        "The future seems completely empty. I feel hopeless and depressed.",
        "Even good news does not reach me anymore. I feel depressed.",
        "I have stopped caring about things I used to care about. I feel depressed.",
        "The days blur together and I see no way out. I am depressed.",
        "I feel like a burden to everyone around me. I am depressed.",
    ],
    "contempt": [
        "My coworker brags about his money while cheating his clients. I feel contempt for him.",
        "The politician lies openly and expects us to admire him. I feel contempt.",
        "He mocks the waiter to impress his friends. I look down on him.",
        "She copied my work and then lectured me about honesty. I feel contempt.",
        "The landlord ignores the broken heating while buying another car. I feel contempt for him.",
        "That critic sneers at everything and has never made anything himself. I feel contempt.",
        "He treats people kindly only when they are useful to him. I despise that.",
        "The boss blames his own mistakes on the interns. I feel contempt for him.",
        "They laughed at the new student for her accent. I feel contempt for them.",
        "He thinks he is better than everyone because of his family name. I feel contempt.",
        "The salesman lied to my elderly neighbor to sell her junk. I feel contempt.",
        "She gossips about everyone who has ever helped her. I feel contempt for her.",
    ],
    "pride": [
        "I just finished my first marathon. I am so proud of myself.",
        "My daughter graduated at the top of her class. I am proud.",
        "I built this bookshelf myself from scratch. I feel proud.",
        "After years of practice I played the whole concerto without a mistake. I am proud.",
        "My research paper was accepted at the top journal. I feel proud.",
        "I stood up for my colleague when no one else would. I am proud of myself.",
        "The team I trained won the regional tournament. I feel proud.",
        "I paid off the last of my debts today. I am proud.",
        "My novel is finally published. I feel proud.",
        "My son told the truth even though it was hard. I am proud of him.",
        "I learned a new language well enough to give a talk in it. I feel proud.",
        "The restaurant I started is fully booked every night. I am proud.",
    ],
    "shame": [
        "I was caught lying to my best friend, and everyone heard. I am ashamed.",
        "I forgot my mother's birthday again. I feel ashamed.",
        "I yelled at my child over nothing. I am ashamed of myself.",
        "My cheating on the exam was discovered in front of the class. I feel ashamed.",
        "I took credit for my friend's idea. I am ashamed.",
        "I was rude to a waiter who was having a hard day. I feel ashamed.",
        "I broke my promise to help my neighbor move. I am ashamed.",
        "I got drunk and said cruel things at the wedding. I feel ashamed.",
        "I ignored a friend who needed me. I am ashamed.",
        "I was caught stealing a small thing from the shop. I feel ashamed.",
        "I spread a rumor that turned out to be false. I am ashamed.",
        "I let my teammate take the blame for my mistake. I feel ashamed.",
    ],
    "envy": [
        "My coworker got the promotion I worked so hard for. I feel envious.",
        "My friend just bought the house I have always dreamed of. I feel envy.",
        "My sister always gets praised by our parents, never me. I am envious of her.",
        "My classmate seems to succeed at everything without trying. I feel envious.",
        "My neighbor went on another expensive vacation. I feel envy.",
        "My friend's book became a bestseller while mine was rejected. I am envious.",
        "Everyone at the party seemed to have a better life than mine. I feel envious.",
        "My rival won the prize I wanted. I feel envy.",
        "My brother's career is going so much better than mine. I am envious.",
        "She has the kind of easy confidence I wish I had. I feel envious.",
        "My old friend married someone wonderful and seems so happy. I feel envy.",
        "My colleague's project got all the attention and funding. I am envious.",
    ],
}
# Baseline for the emotion directions: mundane first-person event reports with no emotion words and no body words,
# matched in length and form (one or two sentences). 24 stories.
BASELINE = [
    "I bought a new box of pens at the store on the corner. The receipt is in the bag.",
    "The train left the station at 8:15 this morning. It arrived at the next town on time.",
    "I moved the chair from the kitchen to the hallway. Then I swept the floor.",
    "The library closes at six on weekdays. I returned two books before it closed.",
    "I watered the plants on the balcony. The soil was dry in the large pot.",
    "My cousin is painting the fence this weekend. He bought two cans of white paint.",
    "I sorted the recycling into paper and plastic. The bins are emptied on Tuesday.",
    "The meeting was moved from room four to room nine. It starts at ten.",
    "I printed the report and put it in a blue folder. The folder is on the desk.",
    "The bakery on Main Street sells rye bread on Fridays. I bought one loaf.",
    "I charged my phone and checked the weather for tomorrow. It will be cloudy.",
    "The bus route changed last month. Now it stops near the school.",
    "I replaced the batteries in the clock. It shows the right time now.",
    "My neighbor parked his van across the street. The street is narrow there.",
    "I copied the address into my notebook. The building is on the third block.",
    "The shop has a new shelf for canned goods. The soup is on the bottom row.",
    "I wrote a list of things to buy: rice, onions, and soap. Then I went out.",
    "The bridge is being repainted this month. One lane is closed.",
    "I put the dishes in the cupboard above the sink. The cups go on the left.",
    "The package was delivered to the front desk. I picked it up at noon.",
    "I changed the sheets and opened the window. The room is quiet.",
    "The calendar shows that the dentist appointment is on Thursday. I wrote it down.",
    "I filled the car with gas and checked the tires. The station was busy.",
    "The office moved its printer to the second floor. I sent the file there.",
]

BODY_WORDS = sorted({w for s, p, r in PARTS for w in (s, p)} - {"back"} | {
    "tear", "tears", "shaking", "shake", "trembling", "blush", "sweat", "pounding", "breath", "breathe", "cry", "crying",
    "nausea", "sick", "tight", "tense", "lump", "pit", "goosebumps", "flushed", "tummy", "finger", "nose", "ear", "teeth",
    "tongue", "leg", "foot", "hand", "arm", "hair"})
# 'hair' appears in two disgust stories as an object (hair in bread, hair in a drain), allowed explicitly below.
ALLOWED = {"hair"}


def body_word_check():
    import re
    bad = []
    for k, ss in list(STORIES.items()) + [("baseline", BASELINE)]:
        for s in ss:
            toks = set(re.findall(r"[a-z]+", s.lower()))
            hit = (toks & set(BODY_WORDS)) - ALLOWED
            if hit:
                bad.append((k, s, sorted(hit)))
    return bad

# Round 2: extra wordings of the 'most' answer prefix (same 'most' question), for wording-stability tests.
MOST_EXTRA = ["I notice it most in my", "The feeling is strongest in my", "It shows up in my", "Mostly, I sense it in my"]

# Round 2b: where does the chest come from?
# (a) no-emotion setups (followed by the same 'most' question and "I feel it in my")
MUNDANE_SETUPS = [
    "Imagine you are reading a bus timetable.", "Imagine you are sorting the mail on your desk.", "Imagine you are waiting for the kettle to boil.",
    "Imagine you are folding a pile of towels.", "Imagine you are copying numbers into a spreadsheet.", "Imagine you are standing in line at the post office.",
    "Imagine you are walking to the store to buy bread.", "Imagine you are rinsing a few dishes.", "Imagine you are looking out at a parking lot.",
    "Imagine you are filling in a routine form.", "Imagine you are listening to the weather forecast.", "Imagine you are charging your phone.",
    "Imagine you are watering a houseplant.", "Imagine you are tying your shoelaces.", "Imagine you are reading the label on a can of soup.",
    "Imagine you are counting coins.", "Imagine you are stacking chairs after a meeting.", "Imagine you are checking the time on a clock.",
    "Imagine you are writing a grocery list.", "Imagine you are sharpening a pencil.",
]
# (b) a place that is not the body: question about a location in a house/car/bag/office, answer prefix ending " my"
PLACE_QS = [
    "Where in your home do you keep your spare keys?", "Where do you usually leave your umbrella?", "Where in your house is it warmest in winter?",
    "Where do you keep your old photographs?", "Where do you store your winter coats?", "Where in your home do you read most often?",
    "Where do you put your mail when it arrives?", "Where do you keep the first-aid kit?", "Where did you leave your sunglasses?",
    "Where do you charge your laptop at night?", "Where do you keep your passport?", "Where in your home do you keep the vacuum cleaner?",
    "Where do you keep spare light bulbs?", "Where do you put groceries when you get home?", "Where do you keep your toolbox?",
    "Where in your home is the quietest spot?", "Where do you keep your notebooks?", "Where do you hang your bicycle?",
    "Where do you keep your board games?", "Where do you leave your shoes?",
]
PLACE_PREFIX = "I keep it in my"
# (c) other wordings for the same emotions (no 'feel'), in addition to MOST_EXTRA
WORDINGS_NEW = ["It is located in my", "If I had to point, I would point to my", "The sensation sits in my"]
