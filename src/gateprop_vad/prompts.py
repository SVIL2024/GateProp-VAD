"""Fixed cross-dataset prompt banks, a UCF-taxonomy-informed Bank A, the Logit-Lens lexicon,
and pre-registered UCF-Crime semantic category keywords.
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple


# ── Locked 16 + 16 Generic Surveillance Prompt Bank (Bank A; 0 dataset tuning) ──
ANOMALY_TEXTS: List[str] = [
    "A violent physical fight breaks out between people in public.",
    "Someone assaults and beats another person aggressively.",
    "A person pulls out a gun and shoots in the scene.",
    "An armed robbery takes place inside a store or on the street.",
    "A thief breaks into a building or commits burglary at night.",
    "A person steals merchandise or shoplifts from a shop.",
    "Someone steals a vehicle, bike, or belongings from an unattended area.",
    "A sudden explosion with bright flash and flying debris occurs.",
    "Flames and thick smoke erupt from arson or an active fire.",
    "A serious road traffic accident and vehicle collision happens.",
    "People vandalize, smash, or deliberately destroy property.",
    "Police officers chase, tackle, and arrest a resisting suspect.",
    "A person abuses or cruelly mistreats a helpless victim.",
    "A dangerous chaotic emergency or criminal incident is occurring.",
    "An unusual threatening action disrupts an otherwise normal scene.",
    "A sudden violent attack causes people to flee in panic.",
]

NORMAL_TEXTS: List[str] = [
    "People walk calmly along a sidewalk in an ordinary public area.",
    "Cars drive smoothly along a road in normal everyday traffic.",
    "Customers browse shelves peacefully inside a retail store.",
    "An empty parking lot or quiet street with no unusual activity.",
    "Employees work normally behind a counter in a calm shop.",
    "Pedestrians cross the street safely during normal daytime hours.",
    "A quiet residential neighborhood or hallway with nothing abnormal.",
    "People stand, sit, and chat peacefully in a public plaza.",
    "Vehicles are parked quietly in a lot with routine movement.",
    "A normal routine surveillance view with no crime, violence, or danger.",
    "Ordinary indoor corridor or office space with calm daily activity.",
    "Quiet nighttime street with occasional normal passing cars.",
    "Shoppers pay calmly at a checkout register with no incident.",
    "A completely safe, peaceful, everyday surveillance video clip.",
    "Normal pedestrian and traffic flow with no emergency or threat.",
    "Static calm scene showing routine background motion only.",
]


# ── Independent Prompt Banks for Table VII Robustness Audit ────────────────────
BANK_B_MINIMAL_ANOM: List[str] = [
    "An abnormal or dangerous event is happening.",
    "Something unlawful, harmful, or violent occurs.",
    "An unexpected hazardous incident disrupts the scene.",
    "A serious emergency or threat is visible.",
]

BANK_B_MINIMAL_NORM: List[str] = [
    "A normal and safe everyday scene.",
    "Ordinary routine activity with nothing unusual.",
    "A calm, peaceful environment without any danger.",
    "Regular background motion with no incident.",
]

BANK_C_PARAPHRASE_ANOM: List[str] = [
    "Individuals engage in a brutal street brawl and physical altercation.",
    "An attacker strikes and injures a pedestrian on camera.",
    "Firearms are discharged during a dangerous public confrontation.",
    "Armed suspects hold up a shop clerk to take cash.",
    "An intruder forces entry into a locked commercial building.",
    "A customer hides unpaid store items and leaves illegally.",
    "Someone unlawfully takes a parked bicycle or car.",
    "A massive detonation triggers smoke and structural destruction.",
    "An intentional blaze engulfs objects in bright fire and smoke.",
    "Motor vehicles collide violently at a busy intersection.",
    "Vandals deliberately break windows and ruin public fixtures.",
    "Law enforcement subdues and detains a fleeing individual.",
    "A vulnerable person or animal suffers physical cruelty.",
    "A sudden crisis creates disorder and urgent danger.",
    "Hostile and alarming behavior disturbs a public setting.",
    "Bystanders scatter rapidly to escape a sudden threat.",
]

BANK_C_PARAPHRASE_NORM: List[str] = [
    "Passersby stroll casually down a quiet urban walkway.",
    "Automobiles travel steadily along lanes under standard road conditions.",
    "Shoppers inspect merchandise calmly along retail aisles.",
    "A deserted lot or calm roadway shows no unexpected activity.",
    "Staff carry out standard daily tasks inside a peaceful store.",
    "Foot traffic moves orderly across a marked crosswalk.",
    "A serene apartment corridor shows ordinary residential life.",
    "Visitors relax and converse safely in an open courtyard.",
    "Parked automobiles sit undisturbed in a quiet garage.",
    "Routine CCTV footage displaying peaceful, law-abiding scenes.",
    "A quiet workplace interior with standard office movement.",
    "An evening street with sparse, orderly passing vehicles.",
    "Patrons wait patiently in line at a retail checkout.",
    "Everyday security footage with zero hazards or disturbances.",
    "Steady flow of commuters and cars under normal conditions.",
    "Calm ambient footage containing only typical background motion.",
]

BANK_D_SINGLE_ANOM: List[str] = [
    "An anomalous, dangerous, or criminal incident is occurring in this video."
]
BANK_D_SINGLE_NORM: List[str] = [
    "A normal, safe, and peaceful routine scene with no anomaly in this video."
]

# ── Taxonomy-Free Generic Pair (Bank D-Gen) ───────────────────────────────
BANK_D_GENERIC_PAIR: Tuple[str, str] = (
    "An abnormal event happens suddenly.",
    "An ordinary event proceeds normally.",
)

# ── Equal-Budget Taxonomy-Free Generic Bank (Bank G16, 16+16) ─────────────
BANK_G16_GENERIC_ANOM: List[str] = [
    "An unexpected hazardous event suddenly disrupts the normal flow of the scene.",
    "People react with visible alarm to a dangerous disturbance nearby.",
    "An irregular and potentially harmful action unfolds in front of the camera.",
    "A sudden disruptive incident breaks the routine pattern of the environment.",
    "Unusual aggressive or reckless behavior creates immediate risk in the area.",
    "An abrupt emergency interrupts ordinary movement across the observed space.",
    "Subjects move erratically in response to an unsafe or threatening occurrence.",
    "A rare anomalous event occurs that deviates sharply from everyday activity.",
    "A hazardous physical disturbance takes place within the monitored view.",
    "Visible disorder and urgent commotion spread across an otherwise quiet setting.",
    "An unsafe deviation from standard public behavior requires immediate attention.",
    "A critical irregular incident alters the expected motion of people or objects.",
    "Someone performs a clearly abnormal and risky action in the camera view.",
    "An alarming disruption unfolds rapidly and endangers nearby bystanders.",
    "The scene displays a distinct safety anomaly rather than routine motion.",
    "An extraordinary threatening event breaks the calm background trajectory.",
]

BANK_G16_GENERIC_NORM: List[str] = [
    "People move steadily through the area during an ordinary calm period.",
    "Everyday routine activity continues smoothly without any unexpected disruption.",
    "The monitored space shows regular predictable motion and no signs of risk.",
    "Individuals pass through the view calmly under completely safe conditions.",
    "Ambient background movement remains stable with nothing irregular happening.",
    "Standard daily patterns unfold peacefully across the observed environment.",
    "Subjects maintain ordinary spacing and pace with zero signs of alarm.",
    "The scene contains only typical low-risk activity and steady trajectories.",
    "Routine public behavior proceeds normally without disturbance or hazard.",
    "A quiet uneventful interval shows expected motion throughout the frame.",
    "People and surrounding objects follow completely regular everyday behavior.",
    "The camera observes calm ordinary movement with no safety concern.",
    "Normal background dynamics continue without any sudden or irregular change.",
    "Everything in the view appears peaceful, orderly, and wholly unremarkable.",
    "Typical daytime or nighttime circulation proceeds smoothly without incident.",
    "A stable routine surveillance clip showing exclusively normal conditions.",
]

PROMPT_BANKS: Dict[str, Tuple[List[str], List[str]]] = {
    "BankA_Orig_16x16": (ANOMALY_TEXTS, NORMAL_TEXTS),
    "BankB_Minimal_4x4": (BANK_B_MINIMAL_ANOM, BANK_B_MINIMAL_NORM),
    "BankC_Paraphrase_16x16": (BANK_C_PARAPHRASE_ANOM, BANK_C_PARAPHRASE_NORM),
    "BankD_Single_1x1": (BANK_D_SINGLE_ANOM, BANK_D_SINGLE_NORM),
    "BankD_Generic_1x1": ([BANK_D_GENERIC_PAIR[0]], [BANK_D_GENERIC_PAIR[1]]),
    "BankG16_Generic_16x16": (BANK_G16_GENERIC_ANOM, BANK_G16_GENERIC_NORM),
}


# ── Generic Anomaly vs. Normal Concept Lexicon for Zero-Gen Logit-Lens ────────
ANOMALY_WORDS: List[str] = [
    "Yes", "yes", "Anomaly", "anomaly", "Abnormal", "abnormal", "Unusual", "unusual",
    "Suspicious", "suspicious", "Dangerous", "dangerous", "Violence", "violence", "Violent", "violent",
    "Crime", "crime", "Criminal", "criminal", "Illegal", "illegal", "Incident", "incident",
    "Emergency", "emergency", "Accident", "accident", "Crash", "crash", "Collision", "collision",
    "Fire", "fire", "Flame", "flame", "Smoke", "smoke", "Explosion", "explosion", "Blast", "blast",
    "Fight", "fight", "Fighting", "fighting", "Assault", "assault", "Attack", "attack", "Hit", "hit",
    "Robbery", "robbery", "Theft", "theft", "Steal", "steal", "Burglary", "burglary", "Thief", "thief",
    "Shooting", "shooting", "Gun", "gun", "Weapon", "weapon", "Knife", "knife",
    "Arrest", "arrest", "Police", "police", "Abuse", "abuse", "Vandalism", "vandalism",
    "Damage", "damage", "Destroy", "destroy", "Panic", "panic", "Chaos", "chaos",
    "Threat", "threat", "Blood", "blood", "Injury", "injury", "Fall", "fall", "Chase", "chase",
]

NORMAL_WORDS: List[str] = [
    "No", "no", "Normal", "normal", "Safe", "safe", "Calm", "calm", "Peaceful", "peaceful",
    "Ordinary", "ordinary", "Routine", "routine", "Regular", "regular", "Usual", "usual",
    "Typical", "typical", "Empty", "empty", "Quiet", "quiet", "Nothing", "nothing", "None", "none",
    "Walking", "walking", "Standing", "standing", "Sitting", "sitting", "Driving", "driving",
    "Shopping", "shopping", "Working", "working", "Waiting", "waiting", "Parking", "parking",
    "Traffic", "traffic", "Pedestrian", "pedestrian", "Customer", "customer", "Street", "street",
    "Store", "store", "Office", "office", "Hallway", "hallway", "Building", "building",
    "Room", "room", "Road", "road", "Day", "day", "Night", "night", "Clean", "clean", "Still", "still",
]


# ── Pre-registered Semantic Keywords per UCF-Crime Category ───────────────────
UCF_CLASS_KEYWORDS: Dict[str, Set[str]] = {
    "Abuse": {"abuse", "violence", "violent", "assault", "attack", "hit", "fight", "fighting", "threat"},
    "Arrest": {"arrest", "police", "chase", "crime", "criminal", "illegal", "suspicious", "incident"},
    "Arson": {"fire", "flame", "smoke", "explosion", "blast", "damage", "destroy", "emergency", "dangerous"},
    "Assault": {"assault", "attack", "fight", "fighting", "hit", "violence", "violent", "abuse", "injury", "blood"},
    "Burglary": {"burglary", "theft", "steal", "thief", "robbery", "crime", "criminal", "illegal", "suspicious", "damage"},
    "Explosion": {"explosion", "blast", "fire", "flame", "smoke", "damage", "destroy", "chaos", "emergency", "panic"},
    "Fighting": {"fight", "fighting", "assault", "attack", "hit", "violence", "violent", "chaos", "panic"},
    "RoadAccidents": {"accident", "crash", "collision", "emergency", "damage", "injury", "dangerous", "incident"},
    "Robbery": {"robbery", "theft", "steal", "thief", "crime", "criminal", "weapon", "gun", "knife", "threat", "illegal"},
    "Shooting": {"shooting", "gun", "weapon", "violence", "violent", "attack", "threat", "police", "blood", "panic", "crime"},
    "Shoplifting": {"theft", "steal", "thief", "robbery", "crime", "criminal", "illegal", "suspicious"},
    "Stealing": {"theft", "steal", "thief", "burglary", "robbery", "crime", "criminal", "illegal", "suspicious"},
    "Vandalism": {"vandalism", "damage", "destroy", "crime", "criminal", "illegal", "violence", "violent"},
}
