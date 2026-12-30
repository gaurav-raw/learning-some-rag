import json 
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH = PROJECT_ROOT/"data"/"movie_data.json"
STOPWORDS = PROJECT_ROOT/"data"/"stopwords.txt"
CACHE_PATH = PROJECT_ROOT/"data"/"cache"

def load_data() -> list[dict]:
    with open(DATA_PATH, "r") as f:
        data = json.load(f)
    return data['movies']

def load_stopwords() -> list[str]:
    with open(STOPWORDS, "r") as f:
        data = f.read().split()
    return data

class Movie:
    id : int
    title : str
    description : str

if (__name__ == "__main__.py"):
    print("you ran the search utils file")
