"""Install or verify the optional HDemucs percussion model. No network call during rendering."""
from assets import download
from cover.backing import DRUM_WEIGHTS, URL, SHA

if __name__ == "__main__":
    download(DRUM_WEIGHTS, URL, SHA)
