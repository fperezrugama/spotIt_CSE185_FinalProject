import os
import shutil

BASE_DIR = "project4_data/03_icon_crops_by_class"
UNSORTED_DIR = os.path.join(BASE_DIR, "_unsorted")
PREVIEW_PATH = "project4_data/current_crop.png"

CLASSES = sorted([
    "lightbulb", "anchor", "apple", "cheese", "spiderweb", "spider", "tree",
    "babybottle", "snowman", "lips", "candle", "cactus", "lock", "carrot",
    "knight", "cat", "dog", "scissors", "key", "trebleclef", "clock", "clown",
    "ladybug", "heart", "pencil", "dolphin", "dinosaur", "hand", "dragon",
    "lightning", "bird", "exclamationpoint", "eye", "fire", "flower",
    "fourleafclover", "ghost", "greensplats", "hammer", "icecube", "igloo",
    "leaf", "moon", "skull", "snowflake", "sun", "sunglasses", "car",
    "tortoise", "stopsign", "water", "zebra", "questionmark", "compassrose",
    "basketball", "gingerbreadman", "cap"
])

def run_labeler():
    files = sorted([f for f in os.listdir(UNSORTED_DIR) if f.endswith(".png")])
    print(f"Found {len(files)} unsorted crops.")
    print("Open 'project4_data/current_crop.png' in VS Code to view each crop live.")
    print("Commands: type prefix (e.g. 'snow'), 'x' to delete noise crop, 'q' to quit.\n")

    for idx, fname in enumerate(files, 1):
        src_path = os.path.join(UNSORTED_DIR, fname)
        shutil.copyfile(src_path, PREVIEW_PATH)

        while True:
            query = input(f"[{idx}/{len(files)}] {fname} -> class prefix: ").strip().lower()
            if query == "q":
                print("Progress saved! Run script again anytime to resume.")
                return
            if query == "x":
                os.remove(src_path)
                print("  Deleted noise crop.")
                break

            if query in CLASSES:
                chosen = query
                shutil.move(src_path, os.path.join(BASE_DIR, chosen, fname))
                print(f"  Moved -> {chosen}/")
                break

            matches = [c for c in CLASSES if c.startswith(query)]
            if len(matches) == 1:
                chosen = matches[0]
                shutil.move(src_path, os.path.join(BASE_DIR, chosen, fname))
                print(f"  Moved -> {chosen}/")
                break
            elif len(matches) > 1:
                print(f"  Multiple matches: {matches} — type 1-2 more letters.")
            else:
                print("  No class starts with that prefix. Try again.")

    if os.path.exists(PREVIEW_PATH):
        os.remove(PREVIEW_PATH)
    if not os.listdir(UNSORTED_DIR):
        os.rmdir(UNSORTED_DIR)
    print("\nAll crops sorted!")

if __name__ == "__main__":
    run_labeler()