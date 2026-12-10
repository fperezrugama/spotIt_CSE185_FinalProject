"""
Symbol class definitions for the Spot It! project.

This module defines the supported symbol categories for each
card edition and provides consistent numerical class labels
for model training, evaluation, and prediction.
"""


# Original Spot It! symbols (Tier 1 and Tier 2)
ORIGINAL_CLASSES = [
    "lightbulb",
    "anchor",
    "apple",
    "cheese",
    "spiderweb",
    "spider",
    "tree",
    "babybottle",
    "snowman",
    "lips",
    "candle",
    "cactus",
    "lock",
    "carrot",
    "knight",
    "cat",
    "dog",
    "scissors",
    "key",
    "trebleclef",
    "clock",
    "clown",
    "ladybug",
    "heart",
    "pencil",
    "dolphin",
    "dinosaur",
    "hand",
    "dragon",
    "lightning",
    "bird",
    "exclamationpoint",
    "eye",
    "fire",
    "flower",
    "fourleafclover",
    "ghost",
    "greensplats",
    "hammer",
    "icecube",
    "igloo",
    "leaf",
    "moon",
    "skull",
    "snowflake",
    "sun",
    "sunglasses",
    "car",
    "tortoise",
    "stopsign",
    "water",
    "zebra",
    "questionmark",
    "compassrose",
    "basketball",
    "gingerbreadman",
    "cap",
]


# National Parks symbols (Tier 3)
NATIONAL_PARKS_CLASSES = [
    "hikingboots",
    "mountainlion",
    "chokecherry",
    "lynx",
    "snowyegret",
    "campfire",
    "bearprint",
    "coyoteprint",
    "prairiedog",
    "alligator",
    "pricklypear",
    "backpack",
    "grizzlybear",
    "oakleafandacorn",
    "columbine",
    "carabiner",
    "bluebonnet",
    "waterbottle",
    "lantern",
    "elk",
    "orchid",
    "firefly",
    "treefrog",
    "quail",
    "pelican",
    "joshuatreeleafandflower",
    "grayfox",
    "pitcherplant",
    "sunflower",
    "bison",
    "poppy",
    "monkeyflower",
    "bat",
    "sequoialeafandcone",
    "deerprint",
    "badger",
    "rabbitprint",
    "bumblebee",
    "skunk",
    "rattlesnake",
    "compass",
    "hornedlizard",
    "bighornsheep",
    "kangaroorat",
    "aspenleafandflower",
    "tent",
    "sleepingbag",
    "red-tailedhawk",
    "pawpaw",
    "tortoise",
    "otter",
    "sycamoreleafandflower",
    "binoculars",
    "plumerialeafandflower",
    "birdprint",
    "forget-me-nots",
    "owl",
]


# San Francisco 49ers symbols (Tier 4)
FORTY_NINERS_CLASSES = [
    "football",
    "50yardline",
    "nflshield",
    "stadium",
    "whistle",
    "referee",
    "penaltyflag",
    "scoreboard",
    "goalpost",
    "yardagemarker",
    "playboard",
    "touchdown",
    "sack",
    "hike",
    "americanflag",
    "watercooler",
    "snackvendor",
    "headphones",
    "lockers",
    "nfclogo",
    "tickets",
    "sanfrancisco49erslogo",
    "sanfrancisco49erswordmark",
    "helmet",
    "homejersey",
    "roadjersey",
    "foreverfaithful",
    "megaphone",
    "cheerleader",
    "number1fan",
    "foamfinger",
    "pennant",
    "mouthguard",
    "jacket",
    "shoulderpads",
    "gloves",
    "cleats",
    "waterbottle",
    "quarterback",
    "runningback",
    "kicker",
    "tackle",
    "huddle",
    "california",
    "thecitybythebay",
    "stateflag",
    "goldengatebridge",
    "hollywood",
    "lombardstreet",
    "rowhome",
    "palmtrees",
    "chinatown",
    "wharf",
    "sunshine",
    "californiaroll",
    "grapes",
    "trolley",
]


# Map each tier to its corresponding symbol categories.
TIER_CLASSES = {
    1: ORIGINAL_CLASSES,
    2: ORIGINAL_CLASSES,
    3: NATIONAL_PARKS_CLASSES,
    4: FORTY_NINERS_CLASSES,
}


def get_classes(tier):
    """
    Return the alphabetically sorted symbol classes for a tier.
    """
    if tier not in TIER_CLASSES:
        raise ValueError("Tier must be 1, 2, 3, or 4.")

    return sorted(TIER_CLASSES[tier])


def get_num_classes(tier):
    """
    Return the total number of symbol classes for a tier.
    """
    return len(get_classes(tier))


def get_class_to_idx(tier):
    """
    Map each symbol name to its numerical class label.
    """
    return {
        name: idx
        for idx, name in enumerate(get_classes(tier))
    }


def get_idx_to_class(tier):
    """
    Map each numerical class label to its symbol name.
    """
    return {
        idx: name
        for idx, name in enumerate(get_classes(tier))
    }
